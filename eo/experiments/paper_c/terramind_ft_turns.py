#!/usr/bin/env python
"""Paper C: output heads that take turns. One new arm on MM-5B, beside terramind_ft_linear.py's:

    O_lin    our pretrained decoder, every weight trained, one linear layer per level on the same 196 image tokens                       (stored)
    O_turns  the same layers, one level after another: the map that L1's layer draws goes into the context as our map codes, then L2's
             layer reads the image written once more, and so on for L3                                                                  (new, here)
The loop, crops, loss, length, saves, maps and counts are terramind_ft.py's, unchanged, as in O_lin. In training too the context holds the
model's own maps; no label enters the pass. The rule was written before any code (plan, Section 33).

    gate                                    CPU  T1-T7, each with a control that must fail
    cost    --expect-gpu CARD               20 steps on training crops, half against full precision; nothing saved or scored
    train   --seed S --expect-gpu CARD      (--smoke cpu)
    given   --run R --expect-gpu CARD       selection crops: do L2 and L3 follow another crop's L1 map? and the scores on training crops
    predict --run R --save score|loss --expect-gpu CARD     the test crops, once both runs are there; needs turns/GO_TEST
    count, read                             CPU
T1 the pass in three parts gives the states of one complete pass over the written sequence (control: another crop's map codes)
T2 L1 depends on no map, L2 on L1's alone, L3 on both (control: an exchanged map changes what comes after it)
T3 a true map, rendered and encoded here, gives the stored codes (control: the next crop's)
T4 every weight trains, and L1's first scores are O_lin's (control: O_lin's table has no rows for maps)
T5 a run stopped after an epoch and resumed ends at the same weights (control: the other seed)
T6 every sentence comes out of planted numbers and is true of thousands of random intervals (control: another case's)
T7 the model's own L1 map given by hand changes nothing (control: another crop's does)
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

_B = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
OUT = Path(os.environ.get("TMFT_TURNS_OUT", str(_B / "turns")))
os.environ["TMFT_CODES_LINEAR"] = str(OUT)                                             # the folder that the frozen loop and reader write to
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np                                                                    # noqa: E402
import terramind_ft_sequence as Q                                                     # noqa: E402

K, L, S = Q.K, Q.L, Q.S
CODE = hashlib.sha256(Path(__file__).read_bytes() + Q.CODE.encode()).hexdigest()
LV, G, SEEDS, SAVES, RATE = (1, 2, 3), 196, (42, 43), ("score", "loss"), 1e-4
LINEAR = _B / "linear"                                                                 # O_lin's folder, only read
LIN = tuple(L.NAME.format(RATE, s) for s in SEEDS)
NAME = "ours_turns_lr{:g}_s{}"
LIMIT = 10.0                                                                          # hours for everything; above it nothing starts
KEEP = int(os.environ.get("TMFT_KEEP", 0))                                            # so many layers keep their inner values instead of working them out again: speed only
_maps = {}


# ------------------------------------------------------------------------------------------------------- the network
def codes_of(m, x, k: int, unlabelled: bool = False):
    """(B, 224, 224) classes -> (B, 196) codes of the frozen map tokenizer, rendered and encoded as the stored maps were (mm5b_root.cmd_maps)."""
    import torch
    from eo.maps import palette as P
    from eo.maps.tokenizers import run_fixed
    dev = str(x.device)
    if dev not in _maps:
        with torch.random.fork_rng():                                                  # building it draws random numbers: dropout must not depend on when it is loaded (T5)
            _maps[dev] = K.Maps(dev, 2 if dev == "cpu" else 0)
    t = _maps[dev]
    if not unlabelled and int(x.min()) < 1:
        raise SystemExit("a head drew unlabelled ground")
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        return run_fixed(t.tok.encode, P.render(x.long(), t.assign[k], t.tok.input_size, P.UNIVERSAL), t.batch).reshape(len(x), G).long()


def drawn(m, h, k: int):
    """The map that a level's layer draws: the best class of every pixel, never "unlabelled", without dropout."""
    import torch
    head, was = m.levels[f"L{k}"], m.training
    with torch.no_grad():
        q = head.eval()([h], (224, 224)).float()
    head.train(was)
    return q[:, 1:].argmax(1) + 1


def part(x, k: int = 1, codes=None):
    """The ids of one part of the sequence. L1's: the image twice. L2's and L3's: the map before it, then the image."""
    import torch
    b = len(x)
    one = lambda v: x.new_full((b, 1), v)
    image = [one(15360), x.reshape(b, G), one(15361)]
    return torch.cat([*(image if k == 1 else [one(Q.BO[k - 1]), Q.S2 + codes, one(Q.EO)]), *image], 1)


def layer(b, x, cos, sin, past_k, past_v):
    """One of our decoder's layers on a part of the sequence, with the keys and values of the parts before it. Returns its own beside the states."""
    import torch
    import torch.nn.functional as F
    n, t, _ = x.shape
    h, A, M = b.input_layernorm(x), b.self_attn, b.mlp
    q, k, v = (A[p](h).view(n, t, -1, 64).transpose(1, 2) for p in ("q_proj", "k_proj", "v_proj"))
    q, k = Q.turn(q, cos, sin).to(v.dtype), Q.turn(k, cos, sin).to(v.dtype)
    if past_k is not None:
        k, v = torch.cat([past_k, k], 2), torch.cat([past_v, v], 2)
    past = k.shape[2] - t
    mask = None if not past else torch.ones(t, past + t, dtype=torch.bool, device=x.device).tril(past)
    K_, V_ = (z.repeat_interleave(S.HEADS // S.KV, 1) for z in (k, v))
    x = x + A["o_proj"](F.scaled_dot_product_attention(q, K_, V_, attn_mask=mask, is_causal=not past).transpose(1, 2).reshape(n, t, S.DIM))
    h = b.post_attention_layernorm(x)
    return x + M["down_proj"](F.silu(M["gate_proj"](h)) * (M["up_proj"](h) / 64)).float() * 64, k, v


def turns(m, x, given=None, seen=None) -> dict:
    """(B, 14, 14) image codes -> level -> (B, 196, DIM), the states its layer reads. given: {level: (B, 196) codes} in place of the model's own maps
    (T1, T2, T7 and `given`). seen: a dict that takes the codes that were used."""
    import torch
    from torch.utils.checkpoint import checkpoint
    E, out, kept, at = m.encoder, {}, [(None, None)] * len(m.encoder.layers), 0
    f = torch.outer(torch.arange(6 * Q.BLOCK, device=x.device).float(), 1.0 / S.THETA ** (torch.arange(0, 64, 2, device=x.device).float() / 64))
    cos, sin = (g(torch.cat([f, f], -1)) for g in (torch.cos, torch.sin))
    codes = None
    for k in LV:
        ids = part(x, k, codes)
        h, n = E.embed_tokens(ids), ids.shape[1]
        for i, b in enumerate(E.layers):
            a = (b, h, cos[at:at + n], sin[at:at + n], *kept[i])
            h, *kv = checkpoint(layer, *a, use_reentrant=False) if torch.is_grad_enabled() and i >= KEEP else layer(*a)
            kept[i] = tuple(kv)
        at += n
        out[k] = E.norm(h)[:, S.COPY:S.COPY + G]
        if k < 3:
            codes = given[k] if given and k in given else codes_of(m, drawn(m, out[k], k), k)
            if seen is not None:
                seen[k] = codes
    return out


def swap(*_):
    """O_lin's loop on this arm's network, in this arm's folder. Returns terramind_ft."""
    TF = L.swap()
    plain = SimpleNamespace(build=TF.build)

    def build(source, decoder, levels=LV, seed=42, pretrained=True):
        if source != "tokens" or tuple(levels) != LV:
            raise SystemExit("one recipe only: the stored tokens and all three levels")
        return Q.network(plain, seed, "classes", pretrained)
    TF.build, TF.plain = build, plain.build
    TF.forward = lambda m, x, source: turns(m, x)
    TF.heads = lambda m, f: {f"L{k}": m.levels[f"L{k}"]([f[k]], (224, 224)) for k in LV}
    TF.run_name = lambda a: NAME.format(a.lr, a.seed) + ("_smoke" if a.smoke else "")
    TF.SAVE_EVERY = 1
    return TF


# ---------------------------------------------------------------------------------------------------------- the runs
def gated() -> None:
    g = json.loads((OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the checks have not passed on this version")


def runs() -> list:
    """Both runs, if they are finished and sound."""
    out = []
    for s in SEEDS:
        f = OUT / "runs" / NAME.format(RATE, s) / "done.json"
        d = json.loads(f.read_text()) if f.exists() else None
        if not d or d["diverged"] or not (d["reread_ok"] and d["wrong_image_ok"] and d["top_ok"]) or d["cfg"]["added_by"] != CODE:
            raise SystemExit(f"the run of seed {s} is not there, or not sound")
        out.append(d["run"])
    return out


def cmd_train(a) -> int:
    if not a.smoke:
        gated()
    TF = swap()
    return TF.cmd_train(argparse.Namespace(cmd="train", way="all", decoder="linear", lr=RATE, schedule="fixed", seed=a.seed, input="tokens", levels=list(LV), smoke=a.smoke, repeat=False,
                                           die_after=a.die_after, expect_gpu=a.expect_gpu, net="ours", start="turns", added_by=CODE))


def cmd_cost(a) -> int:
    """20 steps on training crops, then the same crops in half and in full precision behind the same maps. Nothing is saved or scored."""
    import torch
    import torch.nn.functional as F
    TF = swap()
    gpu = TF.PX.card(a.expect_gpu)
    D, m = TF.Data("tokens"), TF.build("tokens", "linear").cuda().train()
    v = np.sort(D.v.view[D.v.split == "train"].to_numpy())[::97][:640]
    par = {k: torch.from_numpy(p.astype(np.int64)).cuda() for k, p in TF.parents().items()}
    opt, sc, t, loss, skipped = torch.optim.AdamW(m.parameters(), lr=2e-5, weight_decay=TF.WD), torch.amp.GradScaler("cuda"), [], [], 0
    for x, y in D.batches(v):
        torch.cuda.synchronize()
        t0 = time.time()
        x, y = x.cuda(), y.cuda().long()
        with torch.autocast("cuda", dtype=torch.float16):
            o = TF.heads(m, TF.forward(m, x, "tokens"))
        q = sum(F.cross_entropy(z.float(), par[int(k[1])][y], ignore_index=0) for k, z in o.items()) / 3
        opt.zero_grad(set_to_none=True)
        sc.scale(q).backward()
        sc.unscale_(opt)
        skipped += not math.isfinite(float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)))
        sc.step(opt), sc.update()
        loss.append(float(q.detach()))
        torch.cuda.synchronize()
        t.append(time.time() - t0)
    m.eval()
    x, used = next(D.batches(v[:32]))[0].cuda(), {}
    with torch.no_grad():
        full = turns(m, x, seen=used)
        with torch.autocast("cuda", dtype=torch.float16):
            half = turns(m, x, given=used)
            torch.cuda.synchronize()
            t0 = time.time()
            turns(m, x)
            torch.cuda.synchronize()
            look = time.time() - t0
    e = {k: float((full[k].float() - half[k].float()).norm() / full[k].float().norm()) for k in LV}
    peak, step = torch.cuda.max_memory_reserved() / 2 ** 30, float(np.median(t[5:]))
    epoch = step * 316 + look * 56
    hours = {"a_run": (25 * epoch + 4 * 56 * look) / 3600, "test_maps_of_both_runs": 4 * 2 * 106 * look * 1.5 / 3600}
    r = {"when": TF.now(), "gpu": gpu, "layers_kept": KEEP, "seconds_a_step": step, "seconds_a_batch_without_training": look, "peak_GB": round(peak, 2), "loss": [loss[0], loss[-1]], "steps_skipped": skipped,
         "half_against_full_precision": e, "hours": hours | {"in_all": 2 * hours["a_run"] + hours["test_maps_of_both_runs"]}, "code_sha256": CODE}
    r["ok"] = all(map(math.isfinite, loss[5:] + [*e.values()])) and max(e.values()) < 0.05 and peak < 11.3
    r["fits"] = r["ok"] and r["hours"]["in_all"] <= LIMIT
    TF.put(OUT / f"cost_keep{KEEP}.json", r)
    print(json.dumps(r, indent=1))
    return 0 if r["ok"] else 1


def follow(own, given, new) -> dict:
    """Where the given L1 map differs from the model's own: how often the new finer map, read as L1 classes, is the given one, and how often the own one."""
    q = own != given
    return {"pixels": int(q.sum()), "the given map": int((new == given)[q].sum()), "its own map": int((new == own)[q].sum())}


def cmd_given(a) -> int:
    import torch
    import consistency_step6_read as R
    TF = swap()
    gpu = TF.PX.card(a.expect_gpu)
    d = json.loads((OUT / "runs" / a.run / "done.json").read_text())
    m = TF.build("tokens", "linear", LV, d["cfg"]["seed"], False)
    m.load_state_dict(torch.load(OUT / "runs" / a.run / d["top_file"], map_location="cpu", weights_only=True))
    m.cuda().eval()
    D, par = TF.Data("tokens"), {k: torch.from_numpy(v.astype(np.int64)).cuda() for k, v in TF.parents().items()}
    up = {2: torch.zeros(10, dtype=torch.long).cuda(), 3: par[1]}
    up[2][par[2][1:]] = par[1][1:]                                                     # an L2 class's L1 class
    half = lambda: torch.autocast("cuda", dtype=torch.float16)

    def maps(x, given=None, seen=None):
        with torch.no_grad(), half():
            h = turns(m, x, given, seen)
            return {k: drawn(m, h[k], k) for k in LV}
    val = np.sort(D.v.view[D.v.split == "val"].to_numpy())
    other, first, codes = val[R.derangement(len(val), 0)], {}, {}
    for v in np.array_split(val, 56):
        u = {}
        z = maps(torch.from_numpy(np.stack([D.image(i) for i in v])).cuda(), seen=u)
        for j, i in enumerate(v):
            first[int(i)], codes[int(i)] = {k: z[k][j].to(torch.uint8) for k in LV}, u[1][j]
    at = dict(zip(val.tolist(), other.tolist()))
    n = {k: {"pixels": 0, "the given map": 0, "its own map": 0} for k in (2, 3)}
    cm = {w: {k: np.zeros((TF.NCLS[k],) * 2, np.int64) for k in LV} for w in ("selection", "behind another crop's L1", "training")}

    def add(w, z, y):
        t3 = y.cuda().long()
        for k in LV:
            c, t = TF.NCLS[k], par[k][t3]
            cm[w][k] += torch.bincount((t[t > 0] - 1) * c + z[k][t > 0].long() - 1, minlength=c * c).reshape(c, c).cpu().numpy()
    for v in np.array_split(val, 56):
        z = maps(torch.from_numpy(np.stack([D.image(i) for i in v])).cuda(), given={1: torch.stack([codes[at[int(i)]] for i in v])})
        own = {k: torch.stack([first[int(i)][k] for i in v]) for k in LV}
        g = torch.stack([first[at[int(i)]][1] for i in v])
        y = torch.from_numpy(np.stack([D.label(i) for i in v]))
        for k in (2, 3):
            for q, c in follow(own[1], g, up[k][z[k].long()]).items():
                n[k][q] += c
        add("selection", own, y), add("behind another crop's L1", z, y)
    train = np.sort(D.v.view[D.v.split == "train"].to_numpy())
    for v in np.array_split(train[np.linspace(0, len(train) - 1, len(val)).astype(int)], 56):
        add("training", maps(torch.from_numpy(np.stack([D.image(i) for i in v])).cuda()), torch.from_numpy(np.stack([D.label(i) for i in v])))
    share = {f"L{k}": {q: n[k][q] / n[k]["pixels"] for q in ("the given map", "its own map")} for k in (2, 3)}
    r = {"when": TF.now(), "gpu": gpu, "run": a.run, "save": "score", "code_sha256": CODE, "where_the_two_L1_maps_differ": n, "share": share, "follows": all(q["the given map"] > q["its own map"] for q in share.values()),
         "miou": {w: {f"L{k}": TF.score(c) for k, c in z.items()} for w, z in cm.items()}}
    r["scores_come_out_again"] = max(abs(r["miou"]["selection"][k] - d["top_miou"][k]) for k in d["top_miou"]) < 0.3
    TF.put(OUT / f"given_{a.run}.json", r)
    print(json.dumps(r, indent=1))
    return 0 if r["scores_come_out_again"] else 1


def cmd_predict(a) -> int:
    gated()
    if a.run not in runs():
        raise SystemExit("test maps are written once both runs are there")
    swap()
    import terramind_ft_read as RD
    return RD.cmd_predict(argparse.Namespace(run=a.run, split="test", save=a.save, draws=False, limit=0, expect_gpu=a.expect_gpu))


def cmd_count(a) -> int:
    import terramind_ft_among_wrong as AW
    for n in runs():
        for s in SAVES:
            S.cmd_count(argparse.Namespace(who=f"{n}@{s}"))
    AW.BASE = S.BASE
    return AW.cmd_count(argparse.Namespace(o=runs(), folder=OUT, out=OUT / "among_wrong"))


# --------------------------------------------------------------------------------------------------------- the words
ACC = {"a gain": "With output heads that take turns, our decoder scores at least 3 points higher at L3 than with three heads and the best path of the tree. That this comes from knowing the level above is not shown",
       "higher, no gain": "With output heads that take turns, our decoder scores higher at L3 than with three heads and the best path of the tree, but not by our bar of 3 points with both seeds: not a finding",
       "lower": "With output heads that take turns, our decoder scores lower at L3 than with three heads and the best path of the tree",
       "lower, no finding": "With output heads that take turns, our decoder scores lower at L3 than with three heads and the best path of the tree, but by less than 3 points or within a seed gap: not a finding",
       "within the bar": "Output heads that take turns score within 3 points of three heads with the best path of the tree at L3",
       "not found": "We did not find a difference at L3 between output heads that take turns and three heads with the best path of the tree, and one of 3 points or more is not ruled out"}
CON = {"fewer": "Heads that take turns contradict each other less than three heads that do not know each other", "more": "Heads that take turns contradict each other more than three heads that do not know each other",
       "no difference found": "We found no difference in contradictions between heads that take turns and three heads that do not know each other"}
USE = {True: "Its finer levels follow the L1 map that they are given", False: "That its finer levels follow the L1 map that they are given is not shown"}
CARRY = "MM-5B, two seeds, one card, one linear layer per level, a rate that was not searched"


def verdict(c: dict) -> str:
    """c: terramind_ft_read.compare's, O_turns minus O_lin with the best path, L3."""
    w = S.size(c)
    each = [p - q for p, q in zip(*c["seeds"])]
    if w.startswith("higher"):
        return "a gain" if w == "higher" and min(each) >= S.BAR else "higher, no gain"
    return ("lower" if w == "lower" else "lower, no finding") if w.startswith("lower") else w


def contradict(AW, c: dict, wrong: tuple) -> str:
    w = AW.word(c)
    return CON.get(w, f"Heads that take turns against three heads that do not know each other, contradictions: {w}") + AW.noted(c, wrong)


def cmd_read(a) -> int:
    gated()
    import terramind_ft as TF
    import terramind_ft_among_wrong as AW
    import terramind_ft_read as RD
    new = runs()
    done = {n: json.loads((f / "runs" / n / "done.json").read_text()) for f, ns in ((OUT, new), (LINEAR, LIN)) for n in ns}
    bad = [n for n, o in zip(new, LIN) if any(done[n][k] != done[o][k] for k in ("views", "code_sha256", "wd", "clip")) or "TITAN V" not in done[n]["gpu"] or "TITAN V" not in done[o]["gpu"]]
    given = {n: json.loads((OUT / f"given_{n}.json").read_text()) for n in new}
    if bad or any(g["code_sha256"] != CODE or not g["scores_come_out_again"] for g in given.values()):
        raise SystemExit(f"the read is invalid: other crops, another loop or another card {bad}, or the given maps' scores")
    W = RD.R.boot_weights(RD.SCENES)

    def stats(who, folder, way):
        RD.COUNTS = folder / "counts"
        return RD.stats(RD.load(who, way), W)
    z = {k: dict(np.load(f / "among_wrong" / "among_wrong.npz")) for k, f in (("turns", OUT), ("lin", LINEAR))}
    if any(str(q["code"]) != AW.CODE for q in z.values()) or z["turns"]["o"].tolist() != new or z["lin"]["o"].tolist() != list(LIN):
        raise SystemExit("the read is invalid: contradictions counted by another version or for other runs")
    out = {}
    for sv in SAVES:
        m = {(k, w): RD.mean([stats(f"{n}@{sv}", f, w) for n in ns]) for k, ns, f in (("turns", new, OUT), ("lin", LIN, LINEAR)) for w in ("alone", "path", "wrong")}
        if max(p / q for p, q in zip(m["turns", "wrong"]["miou3"]["seeds"], m["turns", "alone"]["miou3"]["seeds"])) >= 0.5:
            raise SystemExit("the read is invalid: another crop's image reads too well")
        D = {n: {k: RD.compare(m[x], m[y], k) for k in S.KEYS} for n, x, y in (("as drawn, against three heads with the best path", ("turns", "alone"), ("lin", "path")), ("as drawn, against three heads as drawn", ("turns", "alone"), ("lin", "alone")),
                                                                             ("both with the best path", ("turns", "path"), ("lin", "path")))}
        own = lambda k: AW.averaged(lambda s: [(z[k][f"O|{sv}|{s}"][:, 3], z[k][f"O|{sv}|{s}"][:, 2])], W)
        wrong = lambda k: float(np.mean([z[k][f"O|{sv}|{s}"][:, 0].sum() for s in SEEDS]))
        c, v = RD.compare(own("turns"), own("lin"), "x"), verdict(D["as drawn, against three heads with the best path"]["miou3"])
        out[sv] = {"accuracy": v, "words": [ACC[v], contradict(AW, c, (wrong("turns"), wrong("lin")))], "differences": D, "contradictions": c, "size": AW.size(c),
                   "seeds": {f"{k}, {w}": {x: y[x]["seeds"] for x in S.KEYS} for (k, w), y in m.items()}}
    use = USE[all(g["follows"] for g in given.values())]
    TF.put(OUT / "read.json", {"when": TF.now(), "code_sha256": CODE, "runs": new, "saves": out, "given": given, "use": use, "carries": CARRY})
    f1 = lambda c: f"{c['difference']:+.1f} [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}], seed by seed " + " and ".join(f"{p - q:+.1f}" for p, q in zip(*c["seeds"])) + f", largest seed gap {c['largest_seed_gap']:.1f}"
    md = [f"# Output heads that take turns, on our decoder ({TF.now()}; MM-5B's 3,389 test crops; {CARRY})", ""]
    for sv, n in zip(SAVES, ("Best-scoring save (decides)", "Lowest-loss save")):
        r = out[sv]
        md += [f"## {n}", "", *(f"- {w}." for w in r["words"]), *(f"- *L3, {k}:* {f1(c['miou3'])}" for k, c in r["differences"].items()), f"- *contradictions where L3 is wrong, against three heads as drawn, %:* {r['size']}", "",
               "| Seeds 42 / 43 | L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % |", "|---" * 7 + "|"]
        md += [f"| {k} | " + " | ".join(" / ".join(f"{q:.{3 if x == 'agree' else 1}f}" for q in s[x]) for x in S.KEYS) + " |" for k, s in r["seeds"].items()] + [""]
    md += [f"- {use}."] + [f"- *{n}:* " + json.dumps({k: g[k] for k in ("share", "miou")}) for n, g in given.items()]
    (OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# --------------------------------------------------------------------------------------------------------- the gate
def few(n: int = 2, split: str = "val", step: int = 600):
    """A few real crops: their image codes and their stored map codes."""
    import torch
    TF = swap()
    D = TF.Data("tokens")
    v = np.sort(D.v.view[D.v.split == split].to_numpy())[::step][:n]
    return TF, D, v, torch.from_numpy(np.stack([D.image(i) for i in v])), {k: torch.from_numpy(Q.stored(TF.PX.TOK)(v, k)) for k in LV}


def t1_t2_t7() -> tuple:
    import torch
    TF, D, v, x, c = few()
    m = TF.build("tokens", "linear").eval()
    gap = lambda p, q: float((p - q).abs().max() / q.abs().max())
    with torch.no_grad():
        g = {1: c[1], 2: c[2]}
        h, whole = turns(m, x, g), lambda c1, c2: m.encoder.states(torch.cat([part(x), part(x, 2, c1), part(x, 3, c2)], 1))[-1]
        w, o = whole(c[1], c[2]), whole(c[1].flip(0), c[2].flip(0))
        at = {k: slice(396 * (k - 1) + S.COPY, 396 * (k - 1) + S.COPY + G) for k in LV}
        one = {"ok": max(gap(h[k], w[:, at[k]]) for k in LV) < 1e-4 and w.shape[1] == 1188, "ctrl": min(gap(h[k], o[:, at[k]]) for k in (2, 3)) > 20 * 1e-4, "largest difference": [gap(h[k], w[:, at[k]]) for k in LV], "behind another crop's maps": [gap(h[k], o[:, at[k]]) for k in LV]}
        a, b = turns(m, x, {1: c[1].flip(0), 2: c[2]}), turns(m, x, {1: c[1], 2: c[2].flip(0)})
        same = lambda p, q: bool(torch.equal(p, q))
        two = {"ok": same(a[1], h[1]) and same(b[1], h[1]) and same(b[2], h[2]), "ctrl": not same(a[2], h[2]) and not same(a[3], h[3]) and not same(b[3], h[3])}
        seen = {}
        y = turns(m, x, seen=seen)
        again, other = turns(m, x, {1: seen[1]}), turns(m, x, {1: seen[1].flip(0)})
        byhand = codes_of(m, drawn(m, y[1], 1), 1)
        seven = {"ok": all(same(again[k], y[k]) for k in LV) and same(byhand, seen[1]), "ctrl": not same(seen[1][0], seen[1][1]) and not same(other[2], y[2]) and not same(other[3], y[3])}
    return one, two, seven


def t3() -> dict:
    import torch
    TF, D, v, x, c = few(24, step=70)
    par = TF.parents()
    y = np.stack([D.label(i) for i in v])
    eq = {k: float((codes_of(None, torch.from_numpy(par[k][y].astype(np.int64)), k, unlabelled=True) == c[k]).float().mean()) for k in LV}
    nx = {k: float((c[k].roll(1, 0) == c[k]).float().mean()) for k in LV}
    return {"ok": min(eq.values()) > 0.995, "ctrl": max(nx.values()) < 0.6, "equal to the stored codes": eq, "the next crop's": nx}


def t4() -> dict:
    import torch
    import torch.nn.functional as F
    TF, D, v, x, c = few()
    m, o = TF.build("tokens", "linear"), TF.plain("tokens", "linear", LV, 42, True)
    with torch.no_grad():
        p, q = m.eval().levels["L1"]([turns(m, x)[1]], (224, 224)), o.eval().levels["L1"]([o.encoder(x)[-1]], (224, 224))
    m.train()
    y = torch.from_numpy(np.stack([D.label(i) for i in v])).long()
    par = {k: torch.from_numpy(z.astype(np.int64)) for k, z in TF.parents().items()}
    sum(F.cross_entropy(z.float(), par[int(k[1])][y], ignore_index=0) for k, z in TF.heads(m, TF.forward(m, x, "tokens")).items()).backward()
    none = [n for n, z in m.named_parameters() if z.grad is None or not bool(z.grad.abs().sum() > 0)]
    g = m.encoder.embed_tokens.weight.grad.abs().sum(1)
    rows = {"codes": int((g[Q.S2:Q.S2 + Q.N] > 0).sum()), "start tokens L1 L2 L3": [bool(g[Q.BO[k]] > 0) for k in LV], "end token": bool(g[Q.EO] > 0)}
    gap = float((p - q).abs().max() / q.abs().max())
    return {"ok": not none and rows["codes"] > 10 and rows["start tokens L1 L2 L3"] == [True, True, False] and rows["end token"] and gap < 1e-4, "ctrl": len(o.encoder.embed_tokens.weight) == Q.S2 < len(m.encoder.embed_tokens.weight),
            "without a gradient": none, "rows": rows, "L1 against O_lin's": gap}


def t5() -> dict:
    """Two epochs of two steps on the CPU with the network's first three layers, in a folder of its own."""
    import shutil
    import subprocess
    h = {}
    for tag, seed, stop in (("whole", 42, False), ("resumed", 42, True), ("other", 43, False)):
        d = OUT / "gate_smoke" / tag
        if d.exists():
            shutil.rmtree(d)
        env = {**os.environ, "TMFT_TURNS_OUT": str(d), "TMFT_LAYERS": "3", "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""}
        for k in ("TMFT_OUT", "TMFT_SAME_OUT", "TMFT_CODES_LINEAR"):
            env.pop(k, None)
        for more in ((["--die-after", "1"], []) if stop else ([],)):
            p = subprocess.run([sys.executable, __file__, "train", "--seed", str(seed), "--smoke", "cpu", "--expect-gpu", "none", *more], env=env, capture_output=True, text=True)
            if p.returncode != (9 if more else 0) or (stop and not more and "resumed after epoch 1" not in p.stdout):
                raise SystemExit(f"{tag}: rc {p.returncode}\n{p.stdout[-1500:]}\n{p.stderr[-3000:]}")
        r = json.loads(next((d / "runs").glob("*/done.json")).read_text())
        h[tag] = r["last_weights_sha256"]
        assert r["encoder_moved"] and not r["diverged"]
        shutil.rmtree(d)
    return {"ok": h["whole"] == h["resumed"], "ctrl": h["whole"] != h["other"]}


def t6() -> dict:
    import terramind_ft_among_wrong as AW
    c = lambda d, lo, hi, gap, each: {"difference": d, "ci": [lo, hi], "largest_seed_gap": gap, "over_gaps": abs(d) > gap, "seeds": [[30 + e for e in each], [30.0, 30.0]], "terramind": 30 + d, "ours": 30.0}
    got = {"a gain": c(4, 2, 6, 1, (3.5, 4.5)), "one seed short": c(4, 2, 6, 1, (2.9, 5.1)), "under the bar": c(2, 1, 3, 1, (2, 2)), "inside a gap": c(5, 2, 8, 6, (3, 7)), "lower": c(-5, -7, -3, 1, (-5, -5)), "a little lower": c(-2, -3, -1, 1, (-2, -2)),
           "the same": c(0.5, -1, 2, 1, (0, 1)), "wide": c(0.5, -4, 5, 1, (0, 1))}
    want = dict(zip(got, ("a gain", "higher, no gain", "higher, no gain", "higher, no gain", "lower", "lower, no finding", "within the bar", "not found")))
    ok = {"planted": {k: verdict(x) for k, x in got.items()} == want, "texts differ": len({*ACC.values(), *CON.values(), *USE.values()}) == 11}
    z, true = np.random.default_rng(0), []
    for _ in range(20000):
        each = z.normal(0, 4, 2) + z.normal(0, 2)
        d = float(each.mean())
        x = c(d, d - z.exponential(2), d + z.exponential(2), float(z.exponential(1.5)), each)
        v, off = verdict(x), x["ci"][0] > 0 or x["ci"][1] < 0
        true.append({"a gain": off and min(each) >= 3 and d > x["largest_seed_gap"], "higher, no gain": off and d > 0 and not (min(each) >= 3 and d > x["largest_seed_gap"]), "lower": off and d <= -3 and -d > x["largest_seed_gap"],
                     "lower, no finding": off and d < 0 and not (d <= -3 and -d > x["largest_seed_gap"]), "within the bar": not off and max(-x["ci"][0], x["ci"][1]) < 3 and x["largest_seed_gap"] < 3, "not found": not off and not (max(-x["ci"][0], x["ci"][1]) < 3 and x["largest_seed_gap"] < 3)}[v])
    ok["20,000 random intervals, every sentence true"] = all(true)
    few_, more = c(-5, -6, -4, 1, (-5, -5)), c(5, 4, 6, 1, (5, 5))
    t = [contradict(AW, q, w) for q, w in ((few_, (3, 2)), (more, (3, 2)), (c(1, -1, 3, 1, (1, 1)), (3, 2)), (c(2, 1, 3, 2.5, (2, 2)), (3, 2)), (c(-2, -3, -1, 1, (-2, -2)), (3, 2)))]
    ok["contradictions"] = t[:3] == [CON["fewer"], CON["more"], CON["no difference found"]] and "no finding" in t[3] and t[4] == CON["fewer"] + AW.NOTE
    a, b, n = (np.array(q) for q in ([1, 1, 2, 2, 3], [1, 2, 1, 3, 3], [1, 2, 2, 3, 1]))
    ok["follow"] = follow(a, b, n) == {"pixels": 3, "the given map": 2, "its own map": 1}
    return {"ok": all(ok.values()), "ctrl": verdict(got["a gain"]) != verdict(got["one seed short"]) and follow(b, a, n) != follow(a, b, n), "failed": [k for k, q in ok.items() if not q]}


def cmd_gate(a) -> int:
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    f = OUT / "gate.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    if res.get("code_sha256") != CODE:
        res = {}
    X = {"T1,T2,T7": t1_t2_t7, "T3": t3, "T4": t4, "T6": t6, "T5": t5}
    for k in a.only.split("+") if a.only else X:
        t = time.time()
        r = X[k]()
        for q, x in zip(k.split(","), r if isinstance(r, tuple) else (r,)):
            res[q] = json.loads(json.dumps(x, default=str))
            print(q, json.dumps(res[q]), f"{time.time() - t:.0f} s", flush=True)
    import terramind_ft as TF
    left = [q for k in X for q in k.split(",") if not (res.get(q, {}).get("ok") and res[q].get("ctrl"))]
    OUT.mkdir(parents=True, exist_ok=True)
    TF.put(f, res | {"when": TF.now(), "code_sha256": CODE, "ok": not left})
    print("gate", "PASS" if not left else f"not passed: {', '.join(left)}")
    return 0 if not left else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("gate", "cost", "train", "given", "predict", "count", "read")}
    for n in ("cost", "train", "given", "predict"):
        p[n].add_argument("--expect-gpu", required=True)
    p["gate"].add_argument("--only", default="")
    p["train"].add_argument("--seed", type=int, choices=SEEDS, required=True)
    p["train"].add_argument("--smoke", choices=("cpu",))
    p["train"].add_argument("--die-after", type=int, default=0)
    for n in ("given", "predict"):
        p[n].add_argument("--run", required=True)
    p["predict"].add_argument("--save", choices=SAVES, required=True)
    a = ap.parse_args()
    return {"gate": cmd_gate, "cost": cmd_cost, "train": cmd_train, "given": cmd_given, "predict": cmd_predict, "count": cmd_count, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
