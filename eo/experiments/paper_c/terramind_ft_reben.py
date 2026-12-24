#!/usr/bin/env python
"""Paper C, TerraMind-B fine-tuned on reBEN (S2 and S1; 5 / 15 / 31 classes) with one decoder per label level.

`mor` env. The training loop, both saves and the checks inside a run are terramind_ft.py's cmd_train, unchanged. This file gives it
reBEN's images, labels, classes, patch draws and length, and holds reBEN's own checks. Test labels are never opened here.
    train --way .. --decoder .. --lr .. --full F --decay D [--input tokens] [--levels 3] [--seed S]      GPU, resumable
          --checkpoint recomputes the encoder's blocks in the backward pass: less card memory, slower; refused on a card unless B11
          passed there on this code
          one epoch of warm-up, the full rate to the end of epoch F, then linearly to 0 over D epochs (D = 0: no decay)
    gate [--only B1,..]        B1, B2, B8 and B10 need a card, and B11 also runs there; records in OUT/reben_gate.json

The images are the packed native rasters our tokens came from (12 S2 bands in DN, S1 in dB as VH, VV; 120 px): turned at 120 px, then
one bilinear step to 224 and the tokenizers' standardization, as our tokenizers got them. The loss and the scores are at 120 px.

GATES, each with a control that must fail
B1  the network's input equals the reference functions' (eo/geobench/benv2.py), S2 and S1 (control: S1's two bands swapped)
B2  that input, through our tokenizers, gives the stored tokens, >= 99.9%, on turned training and on selection patches (controls: the
    next patch's; one turn further)
B3  the encoder equals the released file (control: a fresh init)
B4  no test patch among training and selection rows (control: one planted); 20,000 and 4,000 patches
B5  the draws are our own runs' dataset's, at both seeds (control: the other seed's)
B6  labels equal the root's own turned maps (control: one turn further), and L1 and L2 read off the tree from L3 equal the stored
    L1 and L2 on every training and selection pixel (control: a tree with two leaves swapped)
B7  the scorer is the one our reBEN read uses (control: another matrix); true maps read 100
B8  TerraMind reads our stored codes of each sensor: terramind_ft.py's token check and limits, on S2 and on S1
B9  a run stopped after an epoch and resumed ends where an uninterrupted one does, and so does one with --checkpoint (CPU, tiny;
    control: another seed)
B10 frozen, tokens and L3-only runs work; a frozen encoder does not move (control: a trained one does); the length rule's factors
B11 --checkpoint gives the same loss and the same gradient of every parameter as without it, and does run the blocks twice (CPU in
    fp32, and on a card under fp16; controls: a recompute that loses one block's gradient, which the loss alone cannot see; another seed).
    On a card it is needed only for --checkpoint; `off_again`, the same step twice without it, says how far a card repeats itself
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import terramind_ft as TF                                                            # noqa: E402

PX = TF.PX
TOK = Path("/data/enric/data/reben_hier/tok")
PACK = Path("/data/enric/data/geobench2/benv2/packed")
MODS, TOK_MODS = ("S2L2A", "S1GRD"), ("tok_sen2l2a@224", "tok_sen1grd@224")
NATIVE, E = 120, 20_000 // TF.BATCH
CODE = hashlib.sha256((TF.sha(TF.__file__) + TF.sha(__file__)).encode()).hexdigest()


def tree() -> dict:
    import reben_tree as T
    return json.loads(T.TREE.read_text())


def parents() -> dict:
    """L3 class (0-31) -> its L1 and L2 class; 0 stays 0."""
    t = tree()
    p2, p1 = np.array(t["parent_L3_to_L2"], np.uint8), np.array(t["parent_L2_to_L1"], np.uint8)
    return {1: p1[p2], 2: p2, 3: np.arange(len(p2), dtype=np.uint8)}


# --------------------------------------------------------------------------------------------------- the data
class Data(TF.Data):
    """view -> (its input, its L3 labels at 120 px), both turned to the view's orientation. No test view is known here."""

    def __init__(self, source: str = "pixels"):
        import pandas as pd
        v = pd.read_parquet(TOK / "views.parquet")
        self.v = v[v.split != "test"].reset_index(drop=True)
        self.at = {int(w): (int(r), int(p), int(k), s) for w, r, p, k, s in zip(self.v.view, self.v.row, self.v.pos, self.v.k, self.v.split)}
        self.source = source
        if source == "tokens":                                                # each orientation has its own stored codes
            self.x = [TF.Rows(TOK / f"{m}_tok224" / "tokens.npy") for m in MODS]
        else:
            self.x = [TF.Rows(PACK / f) for f in ("S2.npy", "S1_vhvv.npy")]
        self.y = {s: TF.Rows(f"/data/enric/data/reben_hier/labels/{s}/L3.npy") for s in ("train", "val")}

    def image(self, view: int) -> np.ndarray:
        """(14, 120, 120): S2 in DN, then S1 in dB as stored (VH, VV); or (2, 14, 14) codes."""
        from eo.geobench.s2 import dihedral
        row, _, k, _ = self.at[int(view)]
        if self.source == "tokens":
            return np.stack([x[int(view)].astype(np.int64).reshape(14, 14) for x in self.x])
        return dihedral(np.concatenate([x[row].astype(np.float32) for x in self.x]), k)

    def label(self, view: int) -> np.ndarray:
        from eo.geobench.s2 import dihedral
        _, pos, k, s = self.at[int(view)]
        return dihedral(self.y[s][pos], k)


class Draws:
    """Our own runs' dataset, read only for its patch order and orientation draws (the epoch's order is kept, not redrawn a step)."""

    def __init__(self, split: str, seed: int = 42):
        from eo.data import map_vocab as MV, reben_dataset as RD
        lay = MV.for_total(85680)
        self.ds = RD.RebenDataset(RD.RebenSpec(split=split, base_vocab=lay.base_vocab, map_layout=lay.name), seed=seed, batch=TF.BATCH)
        self.epoch, self.rows = None, None

    def view_at(self, i: int, e: int) -> int:
        if self.epoch != e:
            self.epoch, self.rows = e, self.ds.order(e)
        return self.ds.draw_view(int(self.rows[i]), e)


def split_input(x) -> dict:
    """(B, 14, 120, 120) as Data gives it -> the encoder's two inputs at 224 px."""
    import torch
    from eo.geobench import s2 as G
    from eo.terramesh_tok import contract as C
    x = x.float()
    z = lambda q: torch.tensor(q, dtype=torch.float32, device=x.device).view(1, -1, 1, 1)
    m, s = z(C.V1_TOK_MEAN["S1GRD"]), z(C.V1_TOK_STD["S1GRD"])
    s1 = x[:, [13, 12]]                                                       # stored VH, VV; the tokenizer and TerraMind take VV, VH
    s1 = torch.where(torch.isfinite(s1), s1, m.expand_as(s1))
    return {"S2L2A": G.standardize(G.resample(x[:, :12])), "S1GRD": (G.resample(s1) - m) / s}


# ------------------------------------------------------------------------------------------------- the network
RECOMPUTE = False                                                              # --checkpoint


def build(source: str, decoder: str, levels=(1, 2, 3), seed: int = 42, pretrained: bool = True):
    import functools
    import torch
    from terramind_ft_cost import CLASSES, ThreeLevels
    from terratorch.registry import BACKBONE_REGISTRY as B
    torch.manual_seed(seed)
    load = torch.load
    torch.load = functools.partial(load, mmap=True)
    try:
        m = ThreeLevels(CLASSES["reben"], decoder, MODS, pretrained and source != "tokens", levels)
        if source == "tokens":
            m.encoder = B.build("terramind_v1_base", pretrained=pretrained, modalities=list(TOK_MODS), merge_method="mean")
            m.encoder.tokenizer = torch.nn.ModuleDict()
    finally:
        torch.load = load
    torch.set_float32_matmul_precision("highest")
    if RECOMPUTE:
        from torch.utils.checkpoint import checkpoint
        for b in m.encoder.encoder:
            b.forward = (lambda f: lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k))(b.forward)
    return m


def forward(m, x, source: str):
    return m.encoder({k: x[:, i] for i, k in enumerate(TOK_MODS)} if source == "tokens" else split_input(x))


def run_name(a) -> str:
    lv = "" if a.levels == [1, 2, 3] else "_L" + "".join(map(str, a.levels))
    return f"reben_{a.input}{lv}_{a.way}_{a.decoder}_lr{a.lr:g}_f{a.full}d{a.decay}_s{a.seed}" + ("_smoke" if a.smoke else "")


def factor(step: int, full: int, decay: int) -> float:
    if step < E:
        return step / E
    return 1.0 if step < full * E else max(0.0, ((full + decay) * E - step) / (decay * E))


def install(full: int = 1, decay: int = 1, recompute: bool = False) -> None:
    """Gives terramind_ft.py's loop reBEN's parts; the loop itself is not touched."""
    global RECOMPUTE
    RECOMPUTE = recompute
    TF.Data, TF.parents, TF.build, TF.forward, TF.run_name = Data, parents, build, forward, run_name
    TF.heads = lambda m, f: {k: h(f, (NATIVE, NATIVE)) for k, h in m.levels.items()}
    TF.E, TF.WARM, TF.NCLS, TF.RECORDED, TF.CODE = E, E, {1: 5, 2: 15, 3: 31}, {}, CODE
    TF.EPOCHS = {"fixed": full + decay}
    TF.SAVE_EVERY = 1                                                         # an epoch is about 5 minutes here: a hang costs one at most
    TF.fixed_factor = lambda step: factor(step, full, decay)
    TF.__file__ = str(Path(__file__).resolve())                               # tiny() starts this file
    PX.e6_dataset = lambda split, seed=42, **k: Draws(split, seed)


# ---------------------------------------------------------------------------------------------------- the gates
def picks(n_train: int, n_val: int, seed: int) -> np.ndarray:
    v, g = Data().v, np.random.default_rng(seed)
    return np.concatenate([g.choice(v.view[(v.split == "train") & (v.k > 0)], n_train, False), g.choice(v.view[v.split == "val"], n_val, False)])


def b1_b2() -> dict:
    import torch
    from eo.geobench import benv2 as BV
    from eo.geobench.s2 import dihedral
    from terramesh_tok import tokenizers as T
    sys.path.insert(0, str(TF.REPO / "eo" / "scripts"))
    from tokenize_geobench import encode_fixed
    D, w = Data(), picks(64, 64, 1)
    x = np.stack([D.image(q) for q in w])
    got = split_input(torch.from_numpy(x).cuda())
    ref = {"S2L2A": BV.s2_input(x[:, :12]), "S1GRD": BV.s1_input(x[:, 12:])[0]}
    sw = BV.s1_input(x[:, 12:], swap=True)[0]
    err = {k: float((got[k] - ref[k]).abs().max()) for k in MODS}
    r1 = {"ok": max(err.values()) < 1e-5 and float((got["S1GRD"] - sw).abs().max()) > 0.1, "largest_difference": err, "ctrl_S1_swapped": float((got["S1GRD"] - sw).abs().max())}
    r2 = {}
    turned = split_input(torch.from_numpy(np.stack([dihedral(q, 1) for q in x])).cuda())
    for m in MODS:
        st = np.load(TOK / f"{m}_tok224" / "tokens.npy", mmap_mode="r")[w].astype(np.int64)
        tok = T.build(m, "cuda")
        torch.set_float32_matmul_precision("highest")
        g, h = encode_fixed(tok, got[m]), encode_fixed(tok, turned[m])
        r2[m] = {"train_turned": float((g[:64] == st[:64]).mean()), "selection": float((g[64:] == st[64:]).mean()),
                 "ctrl_next_patch": float((g == np.roll(st, 1, 0)).mean()), "ctrl_one_turn_further": float((h == st).mean())}
        del tok
        torch.cuda.empty_cache()
    ok = all(min(q["train_turned"], q["selection"]) >= 0.999 and max(q["ctrl_next_patch"], q["ctrl_one_turn_further"]) < 0.5 for q in r2.values())
    return {"B1": r1, "B2": {"ok": ok, **r2, "patches": 128}}


def b4_b5_b6() -> dict:
    import pandas as pd
    import reben_root as RR
    D = Data()
    v = pd.read_parquet(TOK / "views.parquet")
    test, mine = set(v.row[v.split == "test"]), {r for r, *_ in D.at.values()}
    n = {s: len({r for r, _, _, q in D.at.values() if q == s}) for s in ("train", "val")}
    b4 = {"ok": not mine & test and bool((mine | {min(test)}) & test) and n == {"train": 20000, "val": 4000}, "patches": n}
    d = {s: Draws("train", s) for s in (42, 43)}
    some = np.random.default_rng(2).choice(20000, 200, False)
    mine_, own = ({(s, e): [f(s, int(i), e) for i in some] for s in d for e in (0, 5, 17)} for f in (lambda s, i, e: d[s].view_at(i, e), lambda s, i, e: d[s].ds.view_at(i, e)))
    b5 = {"ok": mine_ == own and all(mine_[42, e] != own[43, e] for e in (0, 5, 17)) and d[42].ds.epoch_size == E * TF.BATCH, "epochs": [0, 5, 17], "draws": 200}
    w = picks(150, 50, 5)
    lab, ctl = 0, 0
    y = {s: np.load(f"/data/enric/data/reben_hier/labels/{s}/L3.npy", mmap_mode="r") for s in ("train", "val")}
    for q in w:
        _, pos, k, s = D.at[int(q)]
        got = D.label(q)
        lab += np.array_equal(got, RR.view_maps(y[s], np.array([pos]), np.array([k]))[0])
        ctl += np.array_equal(got, RR.view_maps(y[s], np.array([pos]), np.array([(k + 1) % 8]))[0])
    one = sum(len(np.unique(D.label(q))) == 1 for q in w)                     # these look the same however they are turned
    par, eq, bad = parents(), {}, 0
    swapped = par[2].copy()
    i, j = 1, int(np.flatnonzero(par[2] != par[2][1])[1])
    swapped[[i, j]] = swapped[[j, i]]
    for s, t in y.items():
        for lv in (1, 2):
            z = np.load(f"/data/enric/data/reben_hier/labels/{s}/L{lv}.npy", mmap_mode="r")
            eq[f"{s} L{lv}"] = all(np.array_equal(par[lv][t[a:a + 1000]], z[a:a + 1000]) for a in range(0, len(t), 1000))
            if lv == 2:
                bad += sum(not np.array_equal(swapped[t[a:a + 1000]], z[a:a + 1000]) for a in range(0, len(t), 1000))
    b6 = {"ok": lab == 200 and ctl < one + 20 and all(eq.values()) and bad > 0, "labels_equal": lab, "ctrl_one_turn_further": ctl, "one_class_patches": one, "tree_equals_stored": eq,
          "ctrl_swapped_leaves_chunks_wrong": bad, "n": 200, "classes": [int(par[k].max()) for k in (1, 2, 3)]}
    b6["ok"] = b6["ok"] and b6["classes"] == [5, 15, 31]
    return {"B4": b4, "B5": b5, "B6": b6}


def b7() -> dict:
    import reben_paths as RP
    g = np.random.default_rng(0)
    a, b = (g.integers(0, 1000, (31, 31)) for _ in range(2))
    a[7], a[:, 7] = 0, 0                                                      # a class neither seen nor written does not count
    want = 100 * float(RP.miou(a))
    return {"B7": {"ok": abs(TF.score(a) - want) < 1e-12 and abs(TF.score(b) - want) > 1e-3 and TF.score(np.diag(np.arange(1, 32))) == 100.0, "ours": TF.score(a), "the_read's": want, "ctrl": TF.score(b)}}


def b8() -> dict:
    """terramind_ft.py's token check and its limits, one sensor at a time, on 200 selection patches."""
    import torch
    from terratorch.registry import BACKBONE_REGISTRY as B
    D = Data()
    v = D.v[D.v.split == "val"]
    w = np.sort(np.random.default_rng(0).choice(v.view.to_numpy(), 200, replace=False))
    perm, out, n = np.random.default_rng(1).permutation(15360), {}, torch.nn.functional.normalize
    x = torch.from_numpy(np.stack([D.image(q) for q in w]))
    for i, m in enumerate(MODS):
        c = np.load(TOK / f"{m}_tok224" / "tokens.npy", mmap_mode="r")[w].astype(np.int64).reshape(-1, 14, 14)
        f = {}
        for k in ("pixels", "tokens", "permuted ids", "transposed grid"):
            name = m if k == "pixels" else TOK_MODS[i]
            if k in ("pixels", "tokens"):
                net = B.build("terramind_v1_base", pretrained=True, modalities=[name], merge_method="mean").cuda().eval()
                torch.set_float32_matmul_precision("highest")
                if k == "tokens":
                    net.tokenizer = torch.nn.ModuleDict()
            q = {"tokens": c, "permuted ids": perm[c], "transposed grid": c.transpose(0, 2, 1).copy()}.get(k)
            with torch.no_grad():
                f[k] = torch.cat([net({name: split_input(x[a:a + 20].cuda())[m] if q is None else torch.from_numpy(q[a:a + 20]).cuda()})[-1].float().cpu() for a in range(0, 200, 20)])
        g = {k: n(z.mean(1) - z.mean((0, 1)), dim=-1) for k, z in f.items()}
        h = {k: n(z - z.mean(0), dim=-1) for k, z in f.items()}
        crop = {k: int((g[k] @ g["pixels"].T).argmax(1).eq(torch.arange(200)).sum()) for k in f}
        place = {k: float((h[k] @ h["pixels"].transpose(1, 2)).argmax(-1).eq(torch.arange(196)).float().mean()) * 196 for k in f}
        out[m] = {"same_patch_of_200": crop, "same_place_times_chance": place,
                  "ok": crop["tokens"] >= 10 and crop["permuted ids"] <= 5 and place["tokens"] >= 5 and place["transposed grid"] < 0.5 * place["tokens"]}
    return {"B8": {"ok": all(q["ok"] for q in out.values()), **out}}


def b9() -> dict:
    base = ("--way", "all", "--decoder", "upernet", "--lr", "1e-4", "--seed")
    out = {"whole": TF.tiny("whole", *base, "42"), "resumed": TF.tiny("resumed", *base, "42", resume=True),
           "checkpoint": TF.tiny("checkpoint", *base, "42", "--checkpoint"), "ctrl": TF.tiny("ctrl", *base, "43")}
    gap = {k: max(abs(out["whole"]["hist"][e] - out[k]["hist"][e]) for e in out["whole"]["hist"]) for k in out}
    return {"B9": {"ok": max(gap["resumed"], gap["checkpoint"]) < 1e-5 < gap["ctrl"], "loss_difference": gap,
                   "same_weights": {k: out["whole"]["last_weights_sha256"] == q["last_weights_sha256"] for k, q in out.items()}}}


def b11() -> dict:
    """Loss and gradients with and without --checkpoint, both inputs, from the same weights, patches and random state."""
    global RECOMPUTE
    import torch
    import torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D, res = {s: Data(s) for s in ("pixels", "tokens")}, {}
    w = picks(2, 0, 7)
    y = torch.from_numpy(np.stack([D["pixels"].label(q) for q in w])).long().to(dev)
    par = {k: torch.from_numpy(np.asarray(p)).long().to(dev) for k, p in parents().items()}

    def run(source, recompute, seed=42, lose=False):
        global RECOMPUTE
        RECOMPUTE = recompute
        m = build(source, "upernet", seed=seed, pretrained=False).to(dev).train()
        calls, blocks = [0], m.encoder.encoder
        blocks[5].attn.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
        if lose:
            def cut(f):
                def g(x, *a, **k):
                    with torch.no_grad():
                        d = f(x, *a, **k) - x                                 # the block's own part, without its gradient
                    return x + d
                return g
            blocks[5].forward = cut(blocks[5].forward)
        torch.manual_seed(0)
        x = torch.from_numpy(np.stack([D[source].image(q) for q in w])).to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            o = TF.heads(m, forward(m, x, source))
        loss = sum(F.cross_entropy(q.float(), par[int(k[1])][y], ignore_index=0) for k, q in o.items()) / len(o)
        (loss * (1024 if dev == "cuda" else 1)).backward()
        return float(loss), {n: None if p.grad is None else p.grad.float().cpu() for n, p in m.named_parameters()}, calls[0]

    def apart(a, b):
        """The largest relative difference of one parameter's gradient."""
        if any((a[n] is None) != (b[n] is None) for n in a):
            return float("inf")
        return max(float((a[n] - b[n]).norm() / a[n].norm().clamp_min(1e-12)) for n in a if a[n] is not None)

    def worst(a, b):
        """The three parameters furthest apart: relative difference, the gradient's norm, name; and the difference over all of them."""
        both = [n for n in a if a[n] is not None and b[n] is not None]
        d = sorted(((float((a[n] - b[n]).norm() / a[n].norm().clamp_min(1e-12)), float(a[n].norm()), n) for n in both), reverse=True)
        return d[:3] + [math.sqrt(sum(float((a[n] - b[n]).norm()) ** 2 for n in both) / sum(float(a[n].norm()) ** 2 for n in both))]

    limit = {"cpu": 1e-5, "cuda": 1e-2}[dev]
    for s in D:
        l0, g0, c0 = run(s, False)
        q, twice = {}, 0
        l, g, _ = run(s, False)
        q["off_again"] = {"loss": abs(l - l0), "gradient": apart(g0, g), "worst": worst(g0, g)}
        print(s, "off_again", q["off_again"], flush=True)
        for k, a in {"on": {}, "ctrl_lost_gradient": {"lose": True}, "ctrl_other_seed": {"seed": 43}}.items():
            l, g, c = run(s, True, **a)
            q[k] = {"loss": abs(l - l0), "gradient": apart(g0, g), "worst": worst(g0, g)}
            twice = c if k == "on" else twice
            print(s, k, q[k], TF.rss(), "GB", flush=True)
        res[s] = {"loss": l0, "with_gradient": sum(g is not None for g in g0.values()), **q, "block_calls": [c0, twice],
                  "ok": q["on"]["loss"] < limit and q["on"]["gradient"] < limit and [c0, twice] == [1, 2] and q["ctrl_lost_gradient"]["loss"] < limit
                  and q["ctrl_lost_gradient"]["gradient"] > 0.1 and q["ctrl_other_seed"]["loss"] > limit}
    RECOMPUTE = False
    return {f"B11 {dev}": {"ok": all(q["ok"] for q in res.values()), "limit": limit, **res}}


def b10() -> dict:
    runs = {"frozen": ("--way", "frozen", "--decoder", "upernet"), "tokens": ("--way", "all", "--decoder", "upernet", "--input", "tokens"),
            "L3 only": ("--way", "all", "--decoder", "upernet", "--levels", "3")}
    out = {k: TF.tiny(f"b10_{i}", *v, "--lr", "1e-4", on="gpu") for i, (k, v) in enumerate(runs.items())}
    moved = {k: q["encoder_moved"] for k, q in out.items()}
    f = [round(factor(int(x * E), 10, 4), 6) for x in (0, .5, 1, 9.9, 10, 12, 14)]
    flat = factor(39 * E + 5, 40, 0)
    return {"B10": {"ok": list(moved.values()) == [False, True, True] and all(math.isfinite(q["best"]["ce"]) for q in out.values()) and f == [0, round(int(.5 * E) / E, 6), 1, 1, 1, .5, 0] and flat == 1.0,
                    "encoder_moved": moved, "factors": f, "levels_of_L3_only": list(out["L3 only"]["best"]["miou"]), "main_memory_GB": max(q["main_memory_GB"] for q in out.values())}}


def cmd_gate(a) -> int:
    import torch
    torch.set_num_threads(4)
    install()
    names = [f"B{i}" for i in range(1, 11)] + ["B11 cpu"]                       # "B11 cuda" is asked of --checkpoint alone
    fn = {"B1": b1_b2, "B3": lambda: {"B3": TF.k3()["K3"]}, "B4": b4_b5_b6, "B7": b7, "B8": b8, "B9": b9, "B10": b10, "B11": b11}
    f = TF.OUT / "reben_gate.json"
    bad = []
    for k in a.only.split(",") if a.only else list(fn):
        t = time.time()
        r = fn[k]()
        bad += [q for q, z in r.items() if not z["ok"]]
        res = json.loads(f.read_text()) if f.exists() else {}
        res = (res if res.get("code_sha256") == CODE else {}) | r                 # read again: another part may have written meanwhile
        res |= {"when": TF.now(), "code_sha256": CODE, "ok": all(res.get(q, {}).get("ok") for q in names)}
        TF.put(f, json.loads(json.dumps(res, default=str)))
        print(json.dumps(r, default=str), f"{time.time() - t:.0f} s, main memory {TF.rss()} GB", flush=True)
    print("gate", "PASS" if res["ok"] else "not passed: " + ", ".join(k for k in names if not res.get(k, {}).get("ok")))
    if bad:
        print("FAILED here:", ", ".join(bad))
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gate").add_argument("--only", help="B1 (with B2), B3, B4 (with B5, B6), B7, B8, B9, B10, B11")
    p = sub.add_parser("train")
    p.add_argument("--way", choices=("all", "frozen"), required=True)
    p.add_argument("--decoder", choices=("unet", "upernet"), required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--full", type=int)
    p.add_argument("--decay", type=int)
    p.add_argument("--input", choices=("pixels", "tokens"), default="pixels")
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", action="store_true")
    p.add_argument("--smoke", choices=("cpu", "gpu"))
    p.add_argument("--die-after", type=int, default=0)
    p.add_argument("--expect-gpu", default="TITAN V")
    a = ap.parse_args()
    if a.cmd == "gate":
        return cmd_gate(a)
    if a.smoke:
        a.full, a.decay = 1, 1
    if a.full is None or a.decay is None or a.full < 1 or a.decay < 0:
        raise SystemExit("--full and --decay give the length, in epochs")
    if a.checkpoint and a.smoke != "cpu":
        f = TF.OUT / "reben_gate.json"
        g = json.loads(f.read_text()) if f.exists() else {}
        if g.get("code_sha256") != CODE or not g.get("B11 cuda", {}).get("ok"):
            raise SystemExit("--checkpoint has not passed B11 on a card on this code")
    a.schedule, a.repeat = "fixed", False
    install(a.full, a.decay, a.checkpoint)
    return TF.cmd_train(a)


if __name__ == "__main__":
    raise SystemExit(main())
