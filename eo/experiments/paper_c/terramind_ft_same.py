#!/usr/bin/env python
"""Paper C: our pretrained decoder and TerraMind-B under one recipe, from the same stored S2 tokens (MM-5B, one decoder per level).

The loop, crops, views, UPerNet decoders, loss, length, saves, maps and counts are terramind_ft.py's and terramind_ft_read.py's, unchanged.
Only the encoder (--net) and its first weights (--start) are swapped in:
    ours       our decoder's 29 layers, all trained, on the S2 block written twice; features: the second copy's 196 image tokens after
               layers 7, 14, 21 and 29 (after the final norm), as eo/finetune/seg_head.py takes them
    terramind  terramind_v1_base reading the token ids, the stored token arm's network; here only from random weights

    ref                                         CPU, `.venv`  our repo's own model on a few crops, for G1
    gate                                        CPU  G1-G7
    cost    --net N --expect-gpu CARD           a few steps on training crops; nothing saved, nothing scored; memory, time, half precision
    next    --net N --start S                   CPU  the arm's next run, or its choice
    train   --net N --start S --lr X --seed S --expect-gpu CARD
    predict --run R --save score|loss --expect-gpu CARD               the test crops; needs same/GO_TEST
    count   --who R@score|loss                  CPU
    read                                        CPU
G1 the port gives our repo's hidden states, from the ids our repo's dataset writes (control: another crop's; positions restarted at the copy)
G2 the first weights are the base file's, tensor by tensor; a random start has none of them (control)
G3 each token of the second copy sees the whole crop (control: the first copy's first token does not)
G4 half precision: an activation past 65,504 stays finite, and features stay close to full precision (control: the plain way overflows)
G5 the rates' rule on made-up scores (control: another margin changes the choice)
G6 every statement comes out of planted numbers, the worst for us among them
G7 a run stopped after an epoch and resumed ends at the same weights; every weight that is used moves (control: another seed)
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

BASE = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
os.environ["TMFT_OUT"] = os.environ.get("TMFT_SAME_OUT", str(BASE / "same"))
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np                                                                    # noqa: E402

OUT = Path(os.environ["TMFT_OUT"])
CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
N6 = Path("/data/enric/runs/pretrain/a2_seg/base/b10cltrxnct_n6_ext_map_c_ckpt23680")
N6_SHA = "5a79b37547da94ceead41e8f122b0d6e8f30385742420f2addc78d5ffd9ce1b4"
DIM, HEADS, KV, FF, DEPTH, EPS, THETA, STD = 576, 9, 3, 1536, 29, 1e-5, 10000.0, 0.02
TAKE, COPY = (7, 14, 21, 29), 199
RATES, STEP, MARGIN, THIRD, BAR = (2e-5, 1e-4, 5e-4), 5, 2.6343055154989017, 3.0, 3.0      # MARGIN: the token arm's own (stage1.json)
ARMS = (("ours", "pretrained"), ("terramind", "random"), ("ours", "random"))
STORED = "mm5b_tokens_all_upernet_lr2e-05_fixed_s{}"


# ---------------------------------------------------------------------------------------------------- our decoder
def our_ids() -> tuple:
    """The rows our S2 block uses: (first code, BO, EO), from the layout our base was trained with."""
    from eo.data import eo_vocab_nc as V
    i = V.get_modality("S2L2A")
    return int(i.codebook_offset), int(i.bo_id), int(i.eo_id)


def network():
    """The module classes, built on first use: `ref` runs in another environment."""
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.checkpoint import checkpoint

    class Norm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(DIM))

        def forward(self, x):
            x = x.float()
            return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS))

    def turn(x, cos, sin):
        a, b = x.chunk(2, -1)
        return x * cos + torch.cat([-b, a], -1) * sin

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            lin = lambda a, b: nn.Linear(a, b, bias=False)
            self.input_layernorm, self.post_attention_layernorm = Norm(), Norm()
            self.self_attn = nn.ModuleDict({"q_proj": lin(DIM, DIM), "k_proj": lin(DIM, KV * 64), "v_proj": lin(DIM, KV * 64), "o_proj": lin(DIM, DIM)})
            self.mlp = nn.ModuleDict({"gate_proj": lin(DIM, FF), "up_proj": lin(DIM, FF), "down_proj": lin(FF, DIM)})

        def forward(self, x, cos, sin):
            b, n, _ = x.shape
            h, A, M = self.input_layernorm(x), self.self_attn, self.mlp
            q, k, v = (A[p](h).view(b, n, -1, 64).transpose(1, 2) for p in ("q_proj", "k_proj", "v_proj"))
            q, k = turn(q, cos, sin).to(v.dtype), turn(k, cos, sin).to(v.dtype)
            k, v = (z.repeat_interleave(HEADS // KV, 1) for z in (k, v))
            x = x + A["o_proj"](F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, n, DIM))
            h = self.post_attention_layernorm(x)
            # this body writes activations near 65,504, half precision's largest number: carry them 64 times smaller, a power of two
            return x + M["down_proj"](F.silu(M["gate_proj"](h)) * (M["up_proj"](h) / 64)).float() * 64

    class Ours(nn.Module):
        """(B, 14, 14) codes -> twelve feature maps, of which the decoders take 2, 5, 8 and 11. Only the 15,362 table rows that an S2 block
        uses are kept: no other row can change the output or get a gradient."""

        def __init__(self, pretrained: bool):
            super().__init__()
            self.first, self.bo, self.eo = our_ids()
            self.embed_tokens = nn.Embedding(15360 + 2, DIM)
            self.layers = nn.ModuleList([Block() for _ in range(DEPTH)])
            self.norm = Norm()
            self.out_channels = [DIM] * 12
            for p in self.parameters():
                if p.dim() == 2:
                    nn.init.normal_(p, 0.0, STD)
            if pretrained:
                self.load_state_dict(base_weights(self.first, self.bo, self.eo))

        def tokens(self, x):
            b = len(x)
            one = torch.cat([x.new_full((b, 1), 15360), x.reshape(b, 196), x.new_full((b, 1), 15361)], 1)
            return torch.cat([one, one], 1)

        def states(self, ids, upto=None):
            """Hidden states after 0, 1, .. DEPTH layers, the last one normed: transformers' hidden_states."""
            x = self.embed_tokens(ids)
            f = torch.outer(torch.arange(ids.shape[1], device=x.device).float(), 1.0 / THETA ** (torch.arange(0, 64, 2, device=x.device).float() / 64))
            cos, sin = (g(torch.cat([f, f], -1)) for g in (torch.cos, torch.sin))
            out = [x]
            for m in self.layers:
                x = checkpoint(m, x, cos, sin, use_reentrant=False) if torch.is_grad_enabled() else m(x, cos, sin)
                out.append(x)
            return out[:-1] + [self.norm(x)]

        def forward(self, x):
            h = self.states(self.tokens(x))
            f = [h[i][:, COPY:COPY + 196] for i in TAKE]
            return [f[i // 3] for i in range(12)]
    return Ours


def base_weights(first: int, bo: int, eo: int) -> dict:
    """Our base's tensors under the port's names; the table cut to the S2 block's rows."""
    import torch
    from safetensors import safe_open
    h = hashlib.sha256()
    with open(N6 / "model.safetensors", "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    if h.hexdigest() != N6_SHA:
        raise SystemExit("our base is not the recorded file")
    out = {}
    with safe_open(N6 / "model.safetensors", "pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            out[k.removeprefix("model.")] = torch.cat([t[first:first + 15360], t[[bo, eo]]]) if "embed" in k else t
    return out


def swap(net: str, start: str):
    """Put the encoder into terramind_ft's loop. Returns that module."""
    import torch
    import terramind_ft as TF
    import terramind_ft_cost as C
    tm_build = TF.build

    def build(source, decoder, levels=(1, 2, 3), seed=42, pretrained=True):
        if source != "tokens" or decoder != "upernet":
            raise SystemExit("one recipe only: the stored tokens and the UPerNet decoders")
        if net == "terramind":
            return tm_build(source, decoder, levels, seed, pretrained and start == "pretrained")
        torch.manual_seed(seed)
        m = torch.nn.Module()
        m.encoder = network()(pretrained and start == "pretrained")
        m.levels = torch.nn.ModuleDict({f"L{k}": C.Level(m.encoder.out_channels, decoder, C.CLASSES["mm5b"][k - 1]) for k in levels})
        torch.set_float32_matmul_precision("highest")
        return m
    TF.build = build
    if net == "ours":
        TF.forward = lambda m, x, source: m.encoder(x)
    TF.run_name = lambda a: f"{net}_{start}_lr{a.lr:g}_s{a.seed}" + ("_smoke" if a.smoke else "")
    return TF


# ------------------------------------------------------------------------------------------------------- the runs
def gated() -> None:
    g = json.loads((OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the gate has not passed on this version")


def cmd_train(a) -> int:
    if not a.smoke:
        gated()
    TF = swap(a.net, a.start)
    return TF.cmd_train(argparse.Namespace(cmd="train", way="all", decoder="upernet", lr=a.lr, schedule="fixed", seed=a.seed, input="tokens", levels=[1, 2, 3],
                                           smoke=a.smoke, repeat=False, die_after=a.die_after, expect_gpu=a.expect_gpu, net=a.net, start=a.start, added_by=CODE))


def decide(done: dict, pretrained: bool, margin: float = MARGIN) -> dict:
    """{(rate, seed): (mean selection mIoU over the levels, L3's)} -> the arm's next run, or its choice. The token arm's rule: three rates at
    seed 42; the best at an end adds one rate five times further, once; every rate within the margin runs seed 43 too and the best mean of two
    wins; a third seed if the two are more than 3 points apart at L3. From random weights only the best rate gets its second seed."""
    for r in RATES:
        if (r, 42) not in done:
            return {"run": (r, 42)}
    top = max(RATES, key=lambda r: done[r, 42][0])
    far = float(f"{top / STEP if top == RATES[0] else top * STEP:.6g}") if top in (RATES[0], RATES[-1]) else None
    if far and (far, 42) not in done:
        return {"run": (far, 42), "why": "the best rate is at an end"}
    tried = sorted([*RATES] + ([far] if far else []), key=lambda r: -done[r, 42][0])
    close = [r for r in tried if done[tried[0], 42][0] - done[r, 42][0] <= margin] if pretrained else tried[:1]
    for r in close:
        if (r, 43) not in done:
            return {"run": (r, 43), "why": "second seed"}
    win = max(close, key=lambda r: done[r, 42][0] + done[r, 43][0])
    seeds = [42, 43]
    if abs(done[win, 42][1] - done[win, 43][1]) > THIRD:
        if (win, 44) not in done:
            return {"run": (win, 44), "why": "the two seeds are more than 3 points apart at L3"}
        seeds.append(44)
    return {"choice": win, "seeds": seeds, "tried": tried, "close": close, "at_an_end": win in (min(tried), max(tried))}


def finished(net: str, start: str) -> dict:
    out = {}
    for p in sorted((OUT / "runs").glob(f"{net}_{start}_lr*_s*/done.json")):
        d = json.loads(p.read_text())
        if d["cfg"]["smoke"]:
            continue
        if not d["diverged"] and not (d["reread_ok"] and d["wrong_image_ok"] and d["top_ok"]):
            raise SystemExit(f"STOP {d['run']}: its saved weights or its wrong-image control failed")
        q = {} if d["diverged"] else d["miou"][str(d["top"])]
        out[d["cfg"]["lr"], d["cfg"]["seed"]] = (float(np.mean(list(q.values()))), q["L3"]) if q else (0.0, 0.0)
    return out


def cmd_next(a) -> int:
    r = decide(finished(a.net, a.start), a.start == "pretrained")
    print(f"--net {a.net} --start {a.start} --lr {r['run'][0]:g} --seed {r['run'][1]}" if "run" in r else "CHOICE " + json.dumps(r))
    return 0


def chosen(net: str, start: str) -> list:
    r = decide(finished(net, start), start == "pretrained")
    if "choice" not in r:
        raise SystemExit(f"{net}, {start}: not every run is finished")
    return [f"{net}_{start}_lr{r['choice']:g}_s{s}" for s in r["seeds"]]


def cmd_cost(a) -> int:
    """20 steps on training crops, then the same 32 crops in half and in full precision. Nothing is saved or scored."""
    import time
    import torch
    import torch.nn.functional as F
    TF = swap(a.net, a.start)
    gpu = TF.PX.card(a.expect_gpu)
    D, m = TF.Data("tokens"), TF.build("tokens", "upernet").cuda().train()
    v = np.sort(D.v.view[D.v.split == "train"].to_numpy())[:: 97][:640]
    par = {k: torch.from_numpy(p.astype(np.int64)).cuda() for k, p in TF.parents().items()}
    opt, sc, t, loss, skipped = torch.optim.AdamW(m.parameters(), lr=2e-5, weight_decay=TF.WD), torch.amp.GradScaler("cuda"), [], [], 0
    for x, y in D.batches(v):
        torch.cuda.synchronize()
        t0 = time.time()
        x, y = x.cuda(), y.cuda().long()
        with torch.autocast("cuda", dtype=torch.float16):
            o = TF.heads(m, TF.forward(m, x, "tokens"))
        l = sum(F.cross_entropy(q.float(), par[int(k[1])][y], ignore_index=0) for k, q in o.items()) / 3
        opt.zero_grad(set_to_none=True)
        sc.scale(l).backward()
        sc.unscale_(opt)
        skipped += not math.isfinite(float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)))
        sc.step(opt), sc.update()
        loss.append(float(l.detach()))
        torch.cuda.synchronize()
        t.append(time.time() - t0)
    m.eval()
    x = next(D.batches(v[:32]))[0].cuda()
    with torch.no_grad():
        full = TF.forward(m, x, "tokens")
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            half = TF.forward(m, x, "tokens")
    e = [float((p.float() - q.float()).norm() / p.float().norm()) for p, q in zip(full, half)]
    r = {"when": TF.now(), "gpu": gpu, "net": a.net, "seconds_a_step": float(np.median(t[5:])), "peak_GB": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
         "loss": [loss[0], loss[-1]], "steps_skipped": skipped, "half_against_full_precision": max(e), "ok": all(map(math.isfinite, loss[5:] + e)) and max(e) < 0.05 and torch.cuda.max_memory_reserved() < 11.3 * 2 ** 30, "code_sha256": CODE}
    r["hours_for_25_epochs"] = round(r["seconds_a_step"] * 316 * 25 / 3600, 2)
    TF.put(OUT / f"cost_{a.net}_{a.expect_gpu.replace(' ', '')}.json", r)
    print(json.dumps(r, indent=1))
    return 0 if r["ok"] else 1


# ------------------------------------------------------------------------------------------------- maps and counts
def cmd_predict(a) -> int:
    d = json.loads((OUT / "runs" / a.run / "done.json").read_text())["cfg"]
    if a.split == "test" and a.run not in chosen(d["net"], d["start"]):
        raise SystemExit("test maps are written for an arm's chosen runs only, once the arm is finished")
    swap(d["net"], d["start"])
    import terramind_ft_read as RD
    return RD.cmd_predict(argparse.Namespace(run=a.run, split=a.split, save=a.save, draws=False, limit=0, expect_gpu=a.expect_gpu))


def cmd_count(a) -> int:
    import terramind_ft_read as RD
    return RD.cmd_count(argparse.Namespace(who=a.who, ways=None))


# -------------------------------------------------------------------------------------------------- the statements
def size(c: dict) -> str:
    """One difference in points: how far it may be worded. `c` is terramind_ft_read.compare's. The interval covers the test scenes, not the
    starts, so "within the bar" also asks that neither arm's own seeds lie 3 points apart."""
    (lo, hi), d = c["ci"], c["difference"]
    if lo <= 0 <= hi:
        return "within the bar" if max(-lo, hi) < BAR and c["largest_seed_gap"] < BAR else "not found"
    short = [w for w, bad in ((f"under {BAR:.0f} points", abs(d) < BAR), ("within a seed gap", not c["over_gaps"])) if bad]
    return ("higher" if d > 0 else "lower") + (", but " + " and ".join(short) + ": not a finding" if short else "")


NETS = {"higher": "From the same tokens and under one recipe, TerraMind-B's pretrained network scores higher than our pretrained decoder at L3",
        "lower": "From the same tokens and under one recipe, our pretrained decoder scores higher than TerraMind-B's pretrained network at L3 (from pixels, TerraMind-B reads 57.5)",
        "within the bar": "From the same tokens and under one recipe, the two pretrained networks score within 3 points of each other at L3",
        "not found": "From the same tokens and under one recipe, we did not find a difference between the two pretrained networks at L3, and one of 3 points or more is not ruled out"}
WAY = {"higher": "Trained the way TerraMind was, our own decoder scores higher at L3 than with our way of training and writing",
       "lower": "Trained the way TerraMind was, our own decoder scores lower at L3 than with our way of training and writing",
       "within the bar": "Our way of training and writing changes our decoder's L3 score by less than 3 points",
       "not found": "We did not find that our way of training and writing costs our decoder accuracy at L3, and a cost of 3 points or more is not ruled out"}
WORTH = {"higher": "{} pretraining helps on this dataset under this recipe", "lower": "{} network does better from random weights than from its pretrained ones under this recipe",
         "within the bar": "{} pretraining is worth less than 3 points at L3 on this dataset under this recipe", "not found": "We did not find that {} pretraining helps at L3 on this dataset under this recipe"}
MORE = {"higher": "TerraMind-B's pretraining is worth more here than ours", "lower": "Our pretraining is worth more here than TerraMind-B's",
        "within the bar": "The two pretrainings are worth the same here within 3 points", "not found": "Which pretraining is worth more here is not shown"}


def say(texts: dict, c: dict, who: str = "") -> str:
    w = size(c)
    head, _, short = w.partition(", but ")
    return texts[head].format(who) + (f", but {short}" if short else "")


def both(first: str, second: str) -> str:
    return first if first == second else f"{first} (best-scoring save). At the lowest-loss save: {second}"


def twice(a: dict, b: dict) -> dict:
    """a minus b for two differences, each {"point", "reps", "gap"}."""
    import consistency_step6_read as R
    d, g = a["point"] - b["point"], max(a["gap"], b["gap"])
    return {"difference": d, "ci": R.interval(a["reps"] - b["reps"]), "largest_seed_gap": g, "over_gaps": abs(d) > g}


HEAD_TEST = "- *beside, stored (accuracy plan, 6.10):* a U-Net head on our pretrained decoder, adapters only, L3 alone, one seed: 27.58 at L3 (64.13 and 42.86 at L1 and L2 through the tree)"
KEYS = ("miou1", "miou2", "miou3", "agree", "right", "wrong_agree")


def fits_tree(c: dict, RD) -> str:
    """Section 7's rule for agreement, but its "as consistent" only asks that the first is not worse by 0.02. Where the interval leaves room for a
    lead of more than 0.02 the words say so: such a lead may not be read as equality."""
    w = RD.agreement(c).replace("TerraMind ", "")
    return "at least as consistent" if w == "as consistent" and c["ci"][1] > 0.02 else w


def beside(saves: dict, names: tuple, where: str = "") -> list:
    """Every sentence's own difference and interval, both saves: a word never stands without its size."""
    out = []
    for n in names:
        for q, title, f in (("miou3", "L3", "+.1f"), ("agree", "agreement", "+.3f")):
            t = ["{}: {:{f}} [{:{f}}, {:{f}}], largest seed gap {:{g}}".format({"score": "best-scoring save", "loss": "lowest-loss save"}[s], c["difference"], *c["ci"], c["largest_seed_gap"], f=f, g=f[1:])
                 for s, r in saves.items() if q in r["differences"].get(n, {}) for c in [r["differences"][n][q]]]
            out += [f"- *{title}{where}, {n}:* " + "; ".join(t)] if t else []
    return out


def one_save(m: dict, RD) -> dict:
    """m: arm -> terramind_ft_read.mean's. The differences and their words at one save; the random arms may be missing."""
    pairs = {"TerraMind-B minus ours, one recipe": ("tm", "ours"), "ours in this recipe minus our way": ("ours", "own")}
    pairs |= {f"{w}: pretrained minus random": (k, f"{k}_random") for k, w in (("tm", "TerraMind-B"), ("ours", "ours")) if f"{k}_random" in m}
    if {"tm_random", "ours_random"} <= set(m):
        pairs["from random weights, TerraMind-B's network minus ours"] = ("tm_random", "ours_random")
    D = {n: {k: RD.compare(m[x], m[y], k) for k in KEYS} for n, (x, y) in pairs.items()}
    third = lambda n: D[n]["miou3"]
    words = {"the two networks": say(NETS, third("TerraMind-B minus ours, one recipe")), "our way of training and writing": say(WAY, third("ours in this recipe minus our way"))}
    fit = lambda n: fits_tree(D[n]["agree"], RD)
    words["levels fit the tree, TerraMind-B against ours"] = fit("TerraMind-B minus ours, one recipe")
    words["levels fit the tree, ours in this recipe against our separate maps"] = fit("ours in this recipe minus our way")
    for k, who in (("tm", "TerraMind-B's"), ("ours", "Our")):
        n = f"{'TerraMind-B' if k == 'tm' else 'ours'}: pretrained minus random"
        if n in D:
            t = say(WORTH, third(n), who)
            words[f"{who} pretraining"] = t.replace("that Our", "that our")
    if "from random weights, TerraMind-B's network minus ours" in D:
        g = {k: {"point": m[k]["miou3"]["point"] - m[f"{k}_random"]["miou3"]["point"], "reps": m[k]["miou3"]["reps"] - m[f"{k}_random"]["miou3"]["reps"],
                 "gap": max(RD.seed_gap(m[q]["miou3"]["seeds"]) for q in (k, f"{k}_random"))} for k in ("tm", "ours")}
        D["TerraMind-B's gain from pretraining minus ours"] = {"miou3": twice(g["tm"], g["ours"])}
        words["which pretraining is worth more"] = say(MORE, third("TerraMind-B's gain from pretraining minus ours"))
    return {"differences": D, "words": words}


def cmd_read(a) -> int:
    gated()
    import terramind_ft as TF
    import terramind_ft_read as RD
    R = RD.R
    runs = {"ours": chosen("ours", "pretrained")} | {f"{'tm' if n == 'terramind' else n}_random": chosen(n, s) for n, s in ARMS[1:] if not a.first_part}
    old = [STORED.format(s) for s in (42, 43, 44)]
    done = {n: json.loads((OUT / "runs" / n / "done.json").read_text()) for v in runs.values() for n in v} | {n: json.loads((BASE / "runs" / n / "done.json").read_text()) for n in old}
    same = [d["views"] == done[STORED.format(d["cfg"]["seed"])]["views"] for d in done.values()]
    other = done[old[0]]["views"] != done[old[1]]["views"]
    if not all(same) or not other or len({d["code_sha256"] for d in done.values()}) != 1:
        raise SystemExit("the read is invalid: the runs did not see the token arm's crops, or ran another version of the loop")
    W = R.boot_weights(RD.SCENES)

    def stats(who: str, folder: Path, way: str = "alone") -> dict:
        RD.COUNTS = folder / "counts"
        return RD.stats(RD.load(who, way), W)
    res = {}
    for save in ("score", "loss"):
        st = {k: [stats(f"{n}@{save}", OUT) for n in v] for k, v in runs.items()} | {"tm": [stats(f"{n}@{save}", BASE) for n in old]}
        wrong = {n: stats(f"{n}@{save}", OUT if k != "tm" else BASE, "wrong")["miou3"][0] / max(st[k][i]["miou3"][0], 1e-9) for k, v in (runs | {"tm": old}).items() for i, n in enumerate(v)}
        if max(wrong.values()) >= 0.5:
            raise SystemExit(f"the read is invalid: another crop's tokens read too well: {wrong}")
        m = {k: RD.mean(v) for k, v in st.items()} | {"own": RD.mean([stats(o, BASE) for o in RD.OURS])}
        res[save] = one_save(m, RD) | {"seeds": {k: {q: v[q]["seeds"] for q in KEYS} for k, v in m.items()}, "another_crop_share": wrong}
        res[save]["free"] = {w: {k: {q: x["seeds"] for q, x in RD.mean([stats(n if k == "own" else f"{n}@{save}", BASE if k in ("tm", "own") else OUT, w) for n in v]).items() if q in KEYS}
                                 for k, v in (runs | {"tm": old, "own": list(RD.OURS)}).items()} for w in ("tree", "path")}
    words = {k: both(x, res["loss"]["words"][k]) for k, x in res["score"]["words"].items()}
    name = "read_first_part" if a.first_part else "read"
    TF.put(OUT / f"{name}.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "runs": runs | {"tm": old}, "words": words, "saves": res})
    md = [f"# One recipe, the same tokens ({TF.now()}; MM-5B's 3,389 test crops, a further look at them)", ""] + [f"- **{k}:** {x}" for k, x in words.items()]
    rates = {f"{n}, {s}": decide(finished(n, s), s == "pretrained") for n, s in (ARMS[:1] if a.first_part else ARMS)}
    md += [f"- *rate, {k}:* {q['choice']:g}, seeds {q['seeds']}, tried {sorted(q['tried'])}" + ("; **still the best at the end of the range**" if q["at_an_end"] else "") for k, q in rates.items()]
    md += beside(res, tuple(res["score"]["differences"])) + [HEAD_TEST]
    title = {"tm": "TerraMind-B, pretrained", "ours": "ours, pretrained, this recipe", "own": "ours, our own way (Section 14)", "tm_random": "TerraMind-B, random start", "ours_random": "ours, random start"}
    for save, r in res.items():
        row = lambda s: " | ".join(" / ".join(f"{z:.{3 if q == 'agree' else 1}f}" for z in s[q]) for q in KEYS)
        md += ["", f"## {'Best-scoring' if save == 'score' else 'Lowest-loss'} save, seed by seed", "", "| each level alone | L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % |", "|---" * 7 + "|"]
        md += [f"| {title[k]} | {row(s)} |" for k, s in r["seeds"].items()]
        for w, x in r["free"].items():
            md += [f"| {title[k]}, {'parents from the tree' if w == 'tree' else 'best path'} | {row(s)} |" for k, s in x.items()]
        for n, x in r["differences"].items():
            md += ["", f"**{n}**: " + "; ".join(f"{q} {c['difference']:+.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}], seed gap {c['largest_seed_gap']:.3f}" for q, c in x.items())]
    (OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# ---------------------------------------------------------------------------------------------------------- the gate
def cmd_ref(a) -> int:
    """`.venv`: our repo's own dataset and transformers' own model, on four selection crops."""
    import torch
    from eo.data import mm5b_head_dataset as MH
    from eo.data import mm5b_dataset as M
    from transformers import LlamaForCausalLM
    import consistency_step6_pix as PX
    ds = PX.e6_dataset("val")
    views = [int(v) for v in np.sort(ds.views.view)[[3, 500, 1000, 1700]]]
    x = [ds.head_input(v) for v in views]
    ids, pos, am = (torch.stack([q[k] for q in x]) for k in ("input_ids", "position_ids", "attention_mask"))
    m = LlamaForCausalLM.from_pretrained(N6, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    with torch.no_grad():
        run = lambda p: torch.stack([m.model(input_ids=ids, position_ids=p, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states[i] for i in TAKE]).numpy()
        h, c = run(pos), run(pos % 198)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "ref.npz", views=np.array(views), ids=ids.numpy(), states=h, restarted=c)
    print("ref", h.shape, MH.LENGTH, M.BLOCK)
    return 0


def g1() -> dict:
    import torch
    TF = swap("ours", "pretrained")
    z, D, m = np.load(OUT / "ref.npz"), TF.Data("tokens"), network()(True).eval()
    x = torch.from_numpy(np.stack([D.image(v) for v in z["views"]]))
    ids = m.tokens(x)
    row = torch.cat([torch.arange(15360) + m.first, torch.tensor([m.bo, m.eo])])
    with torch.no_grad():
        h = m.states(ids)
        got = np.stack([h[i].numpy() for i in TAKE])
        feat = m(x)
    e = lambda p, q: float(max(np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(p[:, :, COPY:COPY + 196], q[:, :, COPY:COPY + 196])))
    kept = all(np.array_equal(feat[j].numpy(), got[i][:, COPY:COPY + 196]) for i, j in enumerate((2, 5, 8, 11)))
    r = {"ids_equal": bool(np.array_equal(row[ids].numpy(), z["ids"])), "error": e(got, z["states"]), "features_are_the_states": kept,
         "ctrl_other_crop": e(np.roll(got, 1, 1), z["states"]), "ctrl_positions_restarted": e(got, z["restarted"])}
    return {"ok": r["ids_equal"] and kept and r["error"] < 1e-4, "ctrl": min(r["ctrl_other_crop"], r["ctrl_positions_restarted"]) > 100 * max(r["error"], 1e-6), **r}


def g2() -> dict:
    import torch
    from safetensors import safe_open
    w, m, f = {}, network(), safe_open(N6 / "model.safetensors", "pt")
    for k in f.keys():
        w[k.removeprefix("model.")] = f.get_tensor(k)
    first, bo, eo = our_ids()
    w["embed_tokens.weight"] = w["embed_tokens.weight"][list(range(first, first + 15360)) + [bo, eo]]
    a, b = m(True).state_dict(), m(False).state_dict()
    same = lambda q: sum(torch.equal(q[k], w[k]) for k in w if k in q)
    return {"ok": set(a) == set(w) and same(a) == len(w) == 263, "ctrl": same(b) == 0, "tensors": len(w), "equal": same(a), "random_equal": same(b)}


def g3() -> dict:
    import torch
    m = network()(True).eval()
    x = torch.randint(0, 15360, (2, 14, 14), generator=torch.Generator().manual_seed(0))
    y = x.clone()
    y[:, 13, 13] = (y[:, 13, 13] + 1) % 15360
    with torch.no_grad():
        p, q = m.states(m.tokens(x))[-1], m.states(m.tokens(y))[-1]
    d = (p - q).norm(dim=-1).amin(0) / p.norm(dim=-1).mean()
    return {"ok": float(d[COPY:COPY + 196].min()) > 1e-4, "ctrl": float((p - q)[:, :196].abs().max()) == 0.0, "smallest_change_in_the_copy": float(d[COPY:COPY + 196].min())}


def g4() -> dict:
    """One layer with an activation made 65,504 too large, in half precision on the CPU."""
    import torch
    import torch.nn.functional as F
    m = network()(True).eval()
    ids = m.tokens(torch.randint(0, 15360, (1, 14, 14), generator=torch.Generator().manual_seed(1)))
    with torch.no_grad():
        h = m.states(ids)
        tops = [float((h[i + 1] - h[i]).abs().max()) for i in range(DEPTH - 1)]
        i = int(np.argmax(tops))
        b, x = m.layers[i], h[i]
        k = 200000 / tops[i]
        b.mlp["down_proj"].weight.mul_(k)
        t = m.states(ids[:, :2])                                                     # builds nothing: a cheap call that the port still runs after the edit
        f = torch.outer(torch.arange(ids.shape[1]).float(), 1.0 / THETA ** (torch.arange(0, 64, 2).float() / 64))
        cs = [g(torch.cat([f, f], -1)) for g in (torch.cos, torch.sin)]
        full = b(x, *cs)
        with torch.autocast("cpu", dtype=torch.float16):
            half = b(x, *cs)
            n = b.post_attention_layernorm(x)
            plain = b.mlp["down_proj"](F.silu(b.mlp["gate_proj"](n)) * b.mlp["up_proj"](n))
    e = float((half - full).norm() / full.norm())
    return {"ok": bool(torch.isfinite(half).all()) and e < 0.02 and len(t) == DEPTH + 1, "ctrl": not bool(torch.isfinite(plain).all()), "layer": i + 1,
            "largest_activation_as_trained": max(tops), "made": float(full.abs().max()), "error": e}


def g5() -> dict:
    def play(f, pre, **kw):
        done, order = {}, []
        for _ in range(12):
            r = decide(done, pre, **kw)
            if "choice" in r:
                return r, order
            order.append(r["run"])
            done[r["run"]] = f(*r["run"])
        raise RuntimeError("no choice")
    hill = lambda top, slope=4.0, s43=0.0: lambda lr, s: (50 - slope * abs(math.log(lr / top) / math.log(5)) + (s43 if s == 43 else 0),) * 2
    a, oa = play(hill(1e-4), True)
    b, ob = play(hill(4e-6), True)
    c, oc = play(hill(1e-4, 2.0), True)
    d, od = play(hill(2.5e-3), False)
    e, oe = play(hill(1e-4, s43=3.5), True)
    turned = lambda lr, s: ((52.0 if lr == 5e-4 else 50.0 if lr == 1e-4 else 40.0) + (6.0 if s == 43 and lr == 1e-4 else 0.0), 30.0)
    g, _ = play(turned, True)
    h, _ = play(turned, True, margin=1.0)
    lost, _ = play(lambda lr, s: (0.0, 0.0) if lr == 5e-4 else hill(1e-4)(lr, s), True)
    ok = (a["choice"], len(oa)) == (1e-4, 4) and (b["choice"], len(ob), ob[3]) == (4e-6, 5, (4e-6, 42)) and (c["choice"], len(oc)) == (1e-4, 6) \
        and (d["choice"], len(od)) == (2.5e-3, 5) and e["seeds"] == [42, 43, 44] and oe[-1] == (1e-4, 44) and g["choice"] == 1e-4 and lost["choice"] == 1e-4 and b["at_an_end"] and d["at_an_end"] and not a["at_an_end"]
    return {"ok": ok, "ctrl": h["choice"] == 5e-4, "runs": [len(q) for q in (oa, ob, oc, od, oe)]}


def g6() -> dict:
    import terramind_ft_read as RD
    n, z = 1000, np.random.default_rng(0)
    e = {k: z.normal(0, 0.8, n) for k in ("tm", "ours", "own", "tm_random", "ours_random")}

    def arm(k, l3, gap=0.4, agree=0.9, wide=1.0):
        s = [l3 - gap / 2, l3 + gap / 2]
        q = lambda v, w: {"point": float(np.mean(v)), "reps": np.mean(v) + w * e[k], "seeds": [float(x) for x in v]}
        return {x: q(s, wide) for x in ("miou1", "miou2", "miou3", "right", "wrong_agree")} | {"agree": q([agree, agree], 0.002)}

    def words(tm, ours, own=23.6, tr=None, our=None, **kw):
        m = {"tm": arm("tm", tm, agree=0.94, **kw), "ours": arm("ours", ours, **kw), "own": arm("own", own, agree=0.80)}
        if tr is not None:
            m |= {"tm_random": arm("tm_random", tr, **kw), "ours_random": arm("ours_random", our, **kw)}
        return one_save(m, RD)["words"]
    W = lambda x, *k: [x[q] for q in k]
    lead = lambda d, lo, hi, over=True: fits_tree({"difference": d, "ci": (lo, hi), "largest_seed_gap": 0.01, "over_gaps": over}, RD)
    N, Y = "the two networks", "our way of training and writing"
    P = ("TerraMind-B's pretraining", "Our pretraining", "which pretraining is worth more")
    got = {"worst for us": W(words(34.3, 24.0, tr=22, our=24.0), N, Y, *P), "all in our way": W(words(34.3, 34.0), N, Y), "half and half": W(words(34.3, 29), N, Y),
           "ours ahead": W(words(34.3, 39, tr=24, our=22), N, Y, *P), "small": W(words(34.3, 31.6, own=30), N), "in a seed gap": W(words(34.3, 30, gap=5.0), N),
           "wide": W(words(34.3, 34.0, wide=4.0), N), "seeds apart": W(words(34.3, 34.0, gap=4.0), N), "seeds apart, our way": W(words(34.3, 23.8, gap=4.0), Y), "worse than our way": W(words(34.3, 19), Y), "random better": W(words(34.3, 30, tr=20, our=36), *P),
           "a lead that is not equality": [lead(.05, .015, .09), lead(.05, .03, .09, False), lead(0, -.01, .01), lead(-.01, -.015, -.005), lead(.05, .03, .09), lead(-.05, -.09, -.03), lead(0, -.05, .05)],
           "tree": W(words(34.3, 24.0), "levels fit the tree, TerraMind-B against ours", "levels fit the tree, ours in this recipe against our separate maps")}
    worth = {k: {q: v.format(who) for q, v in WORTH.items()} for k, who in (("tm", "TerraMind-B's"), ("our", "Our"))}
    want = {"worst for us": [NETS["higher"], WAY["within the bar"], worth["tm"]["higher"], worth["our"]["within the bar"], MORE["higher"]],
            "all in our way": [NETS["within the bar"], WAY["higher"]], "half and half": [NETS["higher"], WAY["higher"]],
            "ours ahead": [NETS["lower"], WAY["higher"], worth["tm"]["higher"], worth["our"]["higher"], MORE["lower"]],
            "small": [NETS["higher"] + ", but under 3 points: not a finding"], "in a seed gap": [NETS["higher"] + ", but within a seed gap: not a finding"],
            "wide": [NETS["not found"]], "seeds apart": [NETS["not found"]], "seeds apart, our way": [WAY["not found"]], "worse than our way": [WAY["lower"]], "random better": [worth["tm"]["higher"], worth["our"]["lower"], MORE["higher"]],
            "a lead that is not equality": ["at least as consistent"] * 2 + ["as consistent"] * 2 + ["more consistent", "less consistent", "not settled"],
            "tree": ["more consistent", "more consistent"]}
    return {"ok": got == want, "ctrl": got != want | {"worst for us": want["ours ahead"]}, "got": got, "differ": [k for k in want if got[k] != want[k]]}


def tiny(tag: str, *args, resume: bool = False) -> dict:
    import shutil
    import subprocess
    d = OUT / "gate_smoke" / tag                                                      # this gate's own scratch folder
    if d.exists():
        shutil.rmtree(d)
    env = {**os.environ, "TMFT_SAME_OUT": str(d), "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""}
    env.pop("TMFT_OUT")
    go = lambda *x: subprocess.run([sys.executable, __file__, "train", *args, "--smoke", "cpu", "--expect-gpu", "none", *x], env=env, capture_output=True, text=True)
    if resume:
        z = go("--die-after", "1")
        assert z.returncode == 9, z.stderr[-3000:]
    z = go()
    if z.returncode or (resume and "resumed after epoch 1" not in z.stdout):
        raise SystemExit(f"{tag}: rc {z.returncode}\n{z.stdout[-1000:]}\n{z.stderr[-3000:]}")
    r = json.loads(next((d / "runs").glob("*/done.json")).read_text())
    shutil.rmtree(d)
    return r


def g7() -> dict:
    from concurrent.futures import ThreadPoolExecutor
    jobs = {"whole": ("ours", "pretrained", 42, False), "resumed": ("ours", "pretrained", 42, True), "other seed": ("ours", "pretrained", 43, False),
            "ours, random": ("ours", "random", 42, False), "TerraMind, random": ("terramind", "random", 42, False)}
    with ThreadPoolExecutor(int(os.environ.get("JOBS", 1))) as ex:
        q = {k: ex.submit(tiny, k.replace(", ", "_").replace(" ", "_"), "--net", n, "--start", s, "--lr", "1e-4", "--seed", str(d), resume=r) for k, (n, s, d, r) in jobs.items()}
        x = {k: v.result() for k, v in q.items()}
    h = {k: v["last_weights_sha256"] for k, v in x.items()}
    fine = all(v["encoder_moved"] and not v["diverged"] and math.isfinite(v["best"]["ce"]) for v in x.values())
    return {"ok": h["whole"] == h["resumed"] and fine, "ctrl": h["other seed"] != h["whole"] and len({v["init_sha256"] for v in x.values()}) == 4, "main_memory_GB": max(v["main_memory_GB"] for v in x.values())}


def cmd_gate(a) -> int:
    import time
    import torch
    torch.set_num_threads(3)
    f = OUT / "gate.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    if res.get("code_sha256") != CODE:
        res = {}
    G = {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5, "G6": g6, "G7": g7}
    for k in a.only.split(",") if a.only else G:
        t = time.time()
        res[k] = G[k]()
        print(k, json.dumps(res[k], default=str), f"{time.time() - t:.0f} s", flush=True)
    import terramind_ft as TF
    ok = all(res.get(k, {}).get("ok") and res[k].get("ctrl") for k in G)
    TF.put(f, json.loads(json.dumps(res | {"when": TF.now(), "code_sha256": CODE, "ok": ok}, default=str)))
    print("gate", "PASS" if ok else "not passed: " + ", ".join(k for k in G if not (res.get(k, {}).get("ok") and res[k].get("ctrl"))))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("ref", "gate", "cost", "next", "train", "predict", "count", "read")}
    p["gate"].add_argument("--only")
    for n in ("cost", "next", "train"):
        p[n].add_argument("--net", choices=("ours", "terramind"), required=True)
        p[n].add_argument("--start", choices=("pretrained", "random"), default="pretrained" if n == "cost" else None, required=n != "cost")
    for n in ("cost", "train", "predict"):
        p[n].add_argument("--expect-gpu", required=True)
    p["train"].add_argument("--lr", type=float, required=True)
    p["train"].add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    p["train"].add_argument("--smoke", choices=("cpu", "gpu"))
    p["train"].add_argument("--die-after", type=int, default=0)
    p["predict"].add_argument("--run", required=True)
    p["predict"].add_argument("--save", choices=("score", "loss"), required=True)
    p["predict"].add_argument("--split", choices=("val", "test"), default="test")
    p["count"].add_argument("--who", required=True)
    p["read"].add_argument("--first-part", action="store_true", help="the pretrained arms alone, before the random starts are trained")
    a = ap.parse_args()
    if a.cmd == "train" and (a.net, a.start) not in ARMS:
        raise SystemExit("the pretrained token arm is stored already; it is not trained again")
    return {"ref": cmd_ref, "gate": cmd_gate, "cost": cmd_cost, "next": cmd_next, "train": cmd_train, "predict": cmd_predict, "count": cmd_count, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
