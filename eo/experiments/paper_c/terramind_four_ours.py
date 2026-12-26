#!/usr/bin/env python
"""Paper C, C16.TO: our pretrained decoder in TerraMind-B's place, alone on each of the one model's four tasks, from our stored tokens. `mor` env.

The rules are in docs/plans/paper_c_c16_scaling.md, "C16.TO". This is C16.TK (terramind_four_tok.py, frozen) with another encoder. It edits none of the
scripts it imports and replaces five names in them:
    F.build, K.build_tk    terramind_four's own code builds the decoders, from the same seeds, on our network's features instead of TerraMind-B's
    K.GRID                 the three rates of the choice rule, 5e-5, 1e-4 and 2e-4 (the rule itself is TK's)
    F.CODE, K.CODE         the hash in every record and every go: this file and the two it stands on
The network is terramind_ft_same.py's (the one-recipe test on MM-5B): N6 final's 29 layers, every weight trained. It is causal, so the image's block is
written twice and the decoders read the last one: S2, S2 for BEN, CloudSen12 and each date of PASTIS; DEM, S1, S1 for each date of KuroSiwo.
The read and its sentences live in terramind_four_ours_read.py, so that a changed sentence cannot void a trained run.
Commands:
    train   --tasks T --lr --seed [--form] [--recompute]     one run, resumable (terramind_four.cmd_train)
    next | chosen                                            the runs that may start now; the 12 that may touch test
    predict --run R --split val|test                         test needs GO_TEST naming CODE (terramind_four_tok.cmd_predict)
    ref                                                      `.venv`: transformers' own hidden states on stored training tokens, for O1
    gate    [--only O1 ...]                                  O1-O8 and O10 below, CPU (O9 is the read's)

GATES, each with a control that must fail
O1  every tensor is the base file's, the token rows included (control: a fresh network); the hidden states equal transformers' own on the same ids, for S2, S2
    and for DEM, S1, S1 (control: another sample's; positions that start again at every block)
O2  another last code in the first S2 block, the first S1 block or DEM changes all 196 features at all four depths (control: the same change in the last block
    leaves the places before it alone)
O3  the data are TK's own classes; each S1 date meets its own sample's DEM, and every code its own place (control: the dates shuffled)
O4  the decoders come from terramind_four's code and seeds: on 768 channels they are TA's, bit for bit (control: another seed); on ours a tensor's shape differs
    only by the encoder's width
O5  at 16-bit floats the features are finite and close to those at 32 (control: the plain way overflows)
O6  a 4-update CPU run through the frozen trainer: stopped and resumed ends where an uninterrupted one does, and it sees the plan's examples (controls: another
    seed; another seed's list)
O7  the choice rule with these rates on made-up tables, BEN in one and in two averages (control: another margin changes KuroSiwo's form)
O8  test is shut before its own go, and only the 12 chosen runs may touch it (control: validation opens)
O10 training is TK's: only the five names above differ from the frozen modules imported alone, and with TerraMind-B put back as the encoder a short run ends on
    TK's own weights (controls: a planted change of the loss is named; our encoder and another seed end elsewhere)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("TMFT4TO_OUT", "/data/enric/reports/paper_c/thread1/tm_shared/tmft4_ours"))
os.environ["TMFT4TK_OUT"] = str(OUT)                                          # before the imports: the frozen scripts' folders are this arm's
sys.path.insert(0, str(HERE))

import numpy as np                                                            # noqa: E402
import terramind_four_tok as K                                                # noqa: E402
import terramind_ft_same as S                                                 # noqa: E402

F = K.F
K_FROZEN = "2aa53654401ecb344f99b0c98414961a2647bbe0002e41add38272038bb9d997"
S_FROZEN = "5e2a83a839112b7f02ff71e959648b46f4270b201659a6219f5eca360c43087c"
for name, have, want in (("terramind_four_tok.py", K.ME, K_FROZEN), ("terramind_ft_same.py", S.CODE, S_FROZEN)):
    if have != want:
        raise SystemExit(f"{name} is {have[:12]}, not the frozen {want[:12]}")
ME = F.sha(__file__)
CODE = f"{K_FROZEN[:12]}+{S_FROZEN[:12]}+{ME}"
S.N6 = Path(os.environ.get("TO_BASE", str(S.N6)))                             # the map base, 5a79b375...; read and hashed by terramind_ft_same.py
TASKS, SEEDS, GRID = F.TASKS, F.SEEDS, (5e-5, 1e-4, 2e-4)
MODS = {"ben": ("S2L2A",), "cloudsen12": ("S2L2A",), "pastis": ("S2L2A",), "kurosiwo": ("DEM", "S1GRD")}
ORDER = {("S2L2A",): ("S2L2A", "S2L2A"), ("DEM", "S1GRD"): ("DEM", "S1GRD", "S1GRD")}      # the last block is the one the decoders read
ROWS, BLOCK = 15360 + 2, 198                                                  # an input's codes, BO and EO; a block's length
RECOMPUTE, ENCODER = {"on": False}, {"tk": False}                             # tk: gate O10 alone puts TerraMind-B back


# ------------------------------------------------------------------------------------------------- the network
def our_rows(mod: str) -> list:
    """The table rows one input uses: its 15,360 codes, BO and EO, in the layout our base was trained with."""
    from eo.data import eo_vocab_nc as V
    i = V.get_modality(mod)
    return [*range(int(i.codebook_offset), int(i.codebook_offset) + 15360), int(i.bo_id), int(i.eo_id)]


def weights(mods) -> dict:
    """Our base's tensors, the token table cut to the rows these inputs use: no other row can change the output or get a gradient."""
    from safetensors import safe_open
    out = S.base_weights(*S.our_ids())                                        # checks the file's hash
    with safe_open(S.N6 / "model.safetensors", "pt") as f:
        out["embed_tokens.weight"] = f.get_tensor("model.embed_tokens.weight")[[r for m in mods for r in our_rows(m)]].clone()
    return out


def encoder(mods, pretrained: bool):
    import torch
    from torch import nn
    from torch.utils.checkpoint import checkpoint

    class Four(S.network()):
        """TK's inputs, {token input: (n, 14, 14) codes} -> twelve feature maps, of which the decoders take 2, 5, 8 and 11, all at the last block."""

        def __init__(self):
            super().__init__(False)
            self.mods, self.order, self.again = mods, ORDER[mods], RECOMPUTE["on"]
            self.embed_tokens = nn.Embedding(ROWS * len(mods), S.DIM)
            nn.init.normal_(self.embed_tokens.weight, 0.0, S.STD)
            if pretrained:
                self.load_state_dict(weights(mods))

        def block(self, mod: str, x):
            at, b = ROWS * self.mods.index(mod), len(x)
            if x.shape[1:] != (14, 14) or int(x.min()) < 0 or int(x.max()) >= 15360:
                raise ValueError(f"{mod}: {tuple(x.shape)}, codes {int(x.min())} to {int(x.max())}")
            return torch.cat([x.new_full((b, 1), at + 15360), at + x.reshape(b, 196), x.new_full((b, 1), at + 15361)], 1)

        def tokens(self, x: dict):
            return torch.cat([self.block(m, x[K.TOK[m]]) for m in self.order], 1)

        def states(self, ids):
            """terramind_ft_same's own, with its layers computed a second time in the backward pass only if asked (O6 and O10 run both ways)."""
            x = self.embed_tokens(ids)
            f = torch.outer(torch.arange(ids.shape[1], device=x.device).float(), 1.0 / S.THETA ** (torch.arange(0, 64, 2, device=x.device).float() / 64))
            cos, sin = (g(torch.cat([f, f], -1)) for g in (torch.cos, torch.sin))
            out = [x]
            for m in self.layers:
                x = checkpoint(m, x, cos, sin, use_reentrant=False) if self.again and torch.is_grad_enabled() else m(x, cos, sin)
                out.append(x)
            return out[:-1] + [self.norm(x)]

        def forward(self, x: dict):
            h = self.states(self.tokens(x))
            n = BLOCK * len(self.order)
            f = [h[i][:, n - 197:n - 1] for i in S.TAKE]
            return [f[i // 3] for i in range(12)]
    return Four()


def with_encoder(make, tasks, seed: int, form: str):
    """terramind_four's own network and decoders (seeded by task and seed alone), around the encoder that `make` gives."""
    import torch
    from terratorch.registry import BACKBONE_REGISTRY as B
    B.build = lambda *a, **k: make()                                          # shadows the registry's method for this one call
    try:
        m = K.build0(tasks, seed, form, pretrained=False)
    finally:
        del B.build
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    return m


BUILD_TK = K.build_tk


def build_to(tasks, seed: int, form: str = "mean", pretrained: bool = True):
    if ENCODER["tk"]:
        return BUILD_TK(tasks, seed, form, pretrained)
    mods = {MODS[t] for t in tasks}
    if len(mods) != 1:
        raise SystemExit("one task at a time")
    return with_encoder(lambda: encoder(*mods, pretrained), tasks, seed, form)


F.build = K.build_tk = build_to
F.CODE = K.CODE = CODE
K.GRID = GRID                                                                 # K.decide is the rule; F.decide is K.decide


# --------------------------------------------------------------------------------------------------- the commands
def cmd_train(a) -> int:
    RECOMPUTE["on"], ENCODER["tk"] = a.recompute, a.encoder == "tk"
    if a.encoder == "tk" and a.smoke != "cpu":
        raise SystemExit("TerraMind-B is put back in gate O10 only")
    r = F.cmd_train(a)
    f = F.RUNS / F.run_name(a.tasks, a.lr, a.seed, a.form, a.smoke) / "done.json"
    d = json.loads(f.read_text()) if f.exists() else {"to": None}
    if "to" not in d:                                                         # what this run read and how; a finished run is left as it is
        d["to"] = {"code": CODE, "recompute": a.recompute, "encoder": a.encoder, "input": "stored tokens", "order": ORDER[MODS[a.tasks]], "base_sha256": S.N6_SHA}
        F.put(f, d)
    return r


def cmd_ref(a) -> int:
    """`.venv`: transformers' own model on stored training tokens, in the base's own ids."""
    import torch
    from transformers import LlamaForCausalLM
    m = LlamaForCausalLM.from_pretrained(S.N6, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    out = {}
    for t in ("cloudsen12", "kurosiwo"):
        key, rows = K.index(t, "train")
        views = sorted(rows)[100:103]
        tok = {mod: F.Array(p) for mod, p in K.token_files(t, "train").items()}
        x = np.stack([np.stack([tok[K.mod_of(t, f)].read(r) for f, r in zip(K.FRAMES[t], rows[v])]) for v in views]).astype(np.int64)      # (3, frames, 196)
        blk = lambda mod, c: np.concatenate([[our_rows(mod)[-2]], np.asarray(our_rows(mod)[:15360])[c], [our_rows(mod)[-1]]])
        ids = (np.stack([np.concatenate([blk("S2L2A", q[0])] * 2) for q in x]) if t == "cloudsen12" else
               np.stack([np.concatenate([blk("DEM", q[0]), blk("S1GRD", q[j]), blk("S1GRD", q[j])]) for q in x for j in (1, 2, 3)]))
        i = torch.from_numpy(ids)
        pos = torch.arange(i.shape[1]).expand(len(i), -1)
        with torch.no_grad():
            run = lambda p: torch.stack([m.model(input_ids=i, position_ids=p, output_hidden_states=True, use_cache=False).hidden_states[d] for d in S.TAKE]).numpy()
            out |= {f"{t}_x": x.reshape(len(x), -1, 14, 14), f"{t}_ids": ids, f"{t}_states": run(pos), f"{t}_restarted": run(pos % BLOCK)}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "ref.npz", **out)
    print("ref", {k: v.shape for k, v in out.items()})
    return 0


# ------------------------------------------------------------------------------------------------------ the gates
def tiny(tag: str, task: str, seed: int = 42, die: int = 0, form: str = "mean", more=(), script=__file__) -> dict:
    """A 4-update CPU run in its own process and folder, two examples an update."""
    import shutil
    d = OUT / "gate_runs" / tag
    if d.exists():
        shutil.rmtree(d)                                                      # this gate's own folder
    env = {**os.environ, "TMFT4TO_OUT": str(d), "TMFT4TK_OUT": str(d), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "3"), "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [sys.executable, str(script), "train", "--tasks", task, "--lr", "1e-3", "--seed", str(seed), "--form", form, "--smoke", "cpu", *more]
    if die:
        z = subprocess.run(cmd + ["--die-after", str(die)], env=env, capture_output=True, text=True)
        assert z.returncode == 9, z.stderr[-1500:]
    z = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert z.returncode == 0, z.stderr[-1500:]
    r = json.loads(next(d.glob("runs/*/done.json")).read_text())
    r["resumed"] = "resumed after" in z.stdout
    for f in d.glob("runs/*/*.pt"):
        f.unlink()
    return r


def o1() -> dict:
    import torch
    z, r = np.load(OUT / "ref.npz"), {}
    far = lambda p, q: float(max(np.linalg.norm(a[-197:-1] - b[-197:-1]) / np.linalg.norm(b[-197:-1]) for a, b in zip(p.reshape(-1, *p.shape[2:]), q.reshape(-1, *q.shape[2:]))))
    for t in ("cloudsen12", "kurosiwo"):
        m, w = build_to((t,), 42), weights(MODS[t])
        enc = m.encoder.eval()
        x = K.standard_tk(t, torch.from_numpy(z[f"{t}_x"]))
        ids = enc.tokens(x)
        full = torch.tensor([q for mod in MODS[t] for q in our_rows(mod)])[ids].numpy()
        with torch.no_grad():
            h = enc.states(ids)
            got, feat = np.stack([h[i].numpy() for i in S.TAKE]), enc(x)
        a, b = enc.state_dict(), build_to((t,), 42, pretrained=False).encoder.state_dict()
        same = lambda q: sum(torch.equal(q[k], w[k]) for k in w)
        r[t] = {"tensors": len(w), "equal": same(a) if set(a) == set(w) else -1, "fresh_equal": same(b), "ids_equal": bool(np.array_equal(full, z[f"{t}_ids"])), "error": far(got, z[f"{t}_states"]),
                "features_are_the_last_block": all(np.array_equal(feat[j].numpy(), got[i][:, -197:-1]) for i, j in enumerate((2, 5, 8, 11))) and all(f.shape[1:] == (196, S.DIM) for f in feat),
                "ctrl_another_sample": far(np.roll(got, 1 if t == "cloudsen12" else 3, 1), z[f"{t}_states"]), "ctrl_positions_restarted": far(got, z[f"{t}_restarted"]),
                "weights_M": round(sum(p.numel() for p in enc.parameters()) / 1e6, 2)}
    return {"ok": all(v["equal"] == v["tensors"] == 263 and v["ids_equal"] and v["features_are_the_last_block"] and v["error"] < 1e-4 for v in r.values()),
            "ctrl": all(v["fresh_equal"] == 0 and min(v["ctrl_another_sample"], v["ctrl_positions_restarted"]) > 100 * max(v["error"], 1e-6) for v in r.values()), **r}


def o2() -> dict:
    import torch
    r, ok, ctrl = {}, [], []
    for t in ("cloudsen12", "kurosiwo"):
        enc = build_to((t,), 42).encoder.eval().double()                      # 64-bit floats: at 32, one code of the elevation moves the earliest features by no more than rounding
        g = torch.Generator().manual_seed(0)
        ids = enc.tokens({K.TOK[m]: torch.randint(0, 15360, (1, 14, 14), generator=g) for m in MODS[t]})
        last = BLOCK * len(enc.order)

        def feats(q):
            with torch.no_grad():
                h = enc.states(q)
            return torch.stack([h[i][0, last - 197:last - 1] for i in S.TAKE])
        base = feats(ids)
        size = base.norm(dim=-1).mean(1, keepdim=True)
        for j, mod in enumerate(enc.order):
            q = ids.clone()
            p = BLOCK * j + 196                                               # the block's last code
            q[0, p] = ROWS * enc.mods.index(mod) + (int(q[0, p]) - ROWS * enc.mods.index(mod) + 1) % 15360
            d = (feats(q) - base).norm(dim=-1) / size                         # (depth, place)
            if j < len(enc.order) - 1:
                r[f"{t}: block {j + 1}, {mod}"] = {f"after layer {i}": {"smallest": float(q.min()), "median": float(q.median())} for i, q in zip(S.TAKE, d)}
                ok.append(float(d.min()) > 1e-12)
            else:
                r[f"{t}: last block, {mod}, places before the change"] = float(d[:, :195].max())
                ctrl.append(float(d[:, :195].max()) == 0.0 and float(d[:, 195].min()) > 1e-5)
    return {"ok": len(ok) == 3 and all(ok), "ctrl": len(ctrl) == 2 and all(ctrl), "change_as_a_share_of_the_feature": r}


def o3() -> dict:
    import torch
    n = 2
    enc = encoder(MODS["kurosiwo"], False)
    x = torch.stack([torch.stack([1000 * b + 250 * f + torch.arange(196).view(14, 14) for f in range(4)]) for b in range(n)])       # DEM, pre_1, pre_2, post

    def meets(q):
        ids = enc.tokens(K.standard_tk("kurosiwo", q))
        dem, s1 = ids[:, 1:197], ids[:, BLOCK + 1:BLOCK + 197] - ROWS
        want = [(1000 * b, 1000 * b + 250 * (j + 1)) for b in range(n) for j in range(3)]
        place = torch.arange(196)
        return ids.shape == (3 * n, 594) and all(torch.equal(dem[i], d + place) and torch.equal(s1[i], s + place) for i, (d, s) in enumerate(want)) and torch.equal(ids[:, BLOCK:2 * BLOCK], ids[:, 2 * BLOCK:])
    s2 = encoder(MODS["pastis"], False)
    p = torch.stack([torch.stack([1000 * b + 200 * f + torch.arange(196).view(14, 14) for f in range(7)]) for b in range(n)])
    ids = s2.tokens(K.standard_tk("pastis", p))
    dates = ids.shape == (7 * n, 396) and all(torch.equal(ids[7 * b + f, 1:197], 1000 * b + 200 * f + torch.arange(196)) for b in range(n) for f in range(7))
    return {"ok": F.Data is K.TokData and F.standard is K.standard_tk and F.decide is K.decide and F.build is build_to and meets(x) and dates, "ctrl": not meets(x[:, [0, 2, 1, 3]]) and not meets(x.flip(0)),
            "data_class": F.Data.__name__, "kurosiwo_shape": list(enc.tokens(K.standard_tk("kurosiwo", x)).shape)}


def o4() -> dict:
    import torch

    class Wide(torch.nn.Module):
        def __init__(self, c):
            super().__init__()
            self.out_channels = [c] * 12
    r, ok, ctrl = {}, [], []
    for form in ("mean", "concat"):
        real = K.build0(TASKS, 42, form, pretrained=False)
        same, other = with_encoder(lambda: Wide(768), TASKS, 42, form), with_encoder(lambda: Wide(768), TASKS, 43, form)
        ours = with_encoder(lambda: Wide(S.DIM), TASKS, 42, form)
        eq = {t: F.net_hash(real.heads[t]) == F.net_hash(same.heads[t]) for t in TASKS}
        a, b = real.heads.state_dict(), ours.heads.state_dict()
        odd = sorted(k for k in a if a[k].shape != b[k].shape)
        width = lambda p, q: p == q or 4 * q == 3 * p or 4 * (q - 1024) == 3 * (p - 1024)      # 576 of 768 channels, a half or a quarter of them, dates side by side; beside the 1,024 pooled channels
        r[form] = {"on_768_channels_TA's": eq, "tensors": len(a), "another_shape_on_ours": len(odd), "parts": sorted({".".join(k.split(".")[1:3]) for k in odd}), "widths": sorted({(p, q) for k in odd for p, q in zip(a[k].shape, b[k].shape) if p != q})}
        ok.append(all(eq.values()) and set(a) == set(b) and odd and all(width(p, q) for k in odd for p, q in zip(a[k].shape, b[k].shape)))
        ctrl.append(not any(F.net_hash(real.heads[t]) == F.net_hash(other.heads[t]) for t in TASKS))
    one = {t: F.net_hash(build_to((t,), 42, pretrained=False).heads[t]) == F.net_hash(with_encoder(lambda: Wide(S.DIM), TASKS, 42, "mean").heads[t]) for t in ("ben", "kurosiwo")}
    return {"ok": all(ok) and all(one.values()), "ctrl": all(ctrl), "alone_as_among_four": one, **r}


def o5() -> dict:
    import torch
    z, r = np.load(OUT / "ref.npz"), {}
    for t in ("cloudsen12", "kurosiwo"):
        enc = build_to((t,), 42).encoder.eval()
        x = {k: v[:1] for k, v in K.standard_tk(t, torch.from_numpy(z[f"{t}_x"][:1])).items()}
        with torch.no_grad():
            full = enc(x)
            with torch.autocast("cpu", dtype=torch.float16):
                half = enc(x)
        r[t] = {"finite": all(bool(torch.isfinite(h).all()) for h in half), "error": max(float((h.float() - f).norm() / f.norm()) for h, f in zip(half, full))}
    g = S.g4()                                                                # the network's layer with an activation made too large; its control is the plain way
    return {"ok": all(v["finite"] and v["error"] < 0.05 for v in r.values()) and g["ok"], "ctrl": g["ctrl"], **r, "planted": g}


def seen(z, t: str) -> str:
    h = hashlib.sha256().hexdigest()
    for u in range(4):
        v = z[t][z[t][:, 0] == u][:2, 1:].astype(np.int64)
        h = hashlib.sha256((h + hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()).encode()).hexdigest()
    return h


def o6() -> dict:
    t = "cloudsen12"
    a, b, c = tiny("alone", t), tiny("resumed", t, die=2, more=("--recompute",)), tiny("seed43", t, seed=43)
    L = {s: np.load(K.TA_OUT / "lists" / f"{t}_s{s}.npz") for s in (42, 43)}
    k = tiny("floods", "kurosiwo", form="concat", more=("--recompute",))      # six sequences of 594 tokens: 8 GB of main memory do not hold their layers once
    Q = {s: np.load(K.TA_OUT / "lists" / f"kurosiwo_s{s}.npz") for s in (42, 43)}
    return {"ok": a["final_sha256"] == b["final_sha256"] and b["resumed"] and not a["resumed"] and seen(L[42], t) == a["seen"][t] and seen(Q[42], "kurosiwo") == k["seen"]["kurosiwo"]
            and all(q[s]["reread_ok"] for q in (a, k) for s in ("final", "lowest_loss")) and a["code_sha256"] == CODE and all(a["moved"].values()) and all(k["moved"].values()),
            "ctrl": a["final_sha256"] != c["final_sha256"] and seen(L[43], t) != a["seen"][t] and seen(Q[43], "kurosiwo") != k["seen"]["kurosiwo"],
            "the_resumed_run_recomputes_its_layers": b["to"]["recompute"], "val": {q["run"]: q["val_score"] for q in (a, k)}, "record": a["to"]}


def o7() -> dict:
    mean = lambda t, v: {(t, lr, 42, "mean"): x for lr, x in zip(GRID, v)}
    base = {**mean("ben", (72, 74, 73)), **mean("cloudsen12", (60, 62, 61)), **mean("pastis", (40, 42, 41))}
    ku = mean("kurosiwo", (65, 67, 66))
    c = lambda lr: ("kurosiwo", lr, 42, "concat")
    ends = {(t, 1e-4, s, "mean"): 50 for t in TASKS for s in (43, 44)}
    n = K.decide
    got = {"start": sorted({x[1] for x in n({})["ready"]}) + [len(n({})["ready"])], "low edge": n({**mean("cloudsen12", (62, 61, 60))})["ready"][0] if n({**mean("cloudsen12", (62, 61, 60))})["ready"] else None,
           "high edge": [x for x in n({**base, **mean("kurosiwo", (65, 66, 67))})["ready"] if x[0] == "kurosiwo"], "form asked": [x for x in n({**base, **ku})["ready"] if x[2] == 42],
           "tie keeps the mean": n({**base, **ku, c(1e-4): 67.4})["form"], "side by side wins": n({**base, **ku, c(1e-4): 67.6})["form"], "end": n({**base, **ku, c(1e-4): 60, **ends})["end"],
           "chosen": sorted(K.chosen(n({**base, **ku, c(1e-4): 60, **ends})))[:2], "far end wins": n({**base, **ku, ("pastis", 5e-5, 42, "mean"): 45, ("pastis", 2.5e-5, 42, "mean"): 46})["pick"]["pastis"],
           "one task alone": [x for x in n(mean("cloudsen12", (60, 62, 61)))["ready"] if x[0] == "cloudsen12"], "diverged": "stop" in n({**base, **ku, c(1e-4): 60, ("pastis", 1e-4, 43, "mean"): -1}),
           "two averages": F.rule({**{k: {"micro": v, "macro": v} for k, v in {**base, **ku, c(1e-4): 60}.items() if k[0] != "ben"},
                                   **{("ben", lr, 42, "mean"): {"micro": a, "macro": b} for lr, a, b in ((5e-5, 74, 70), (1e-4, 76, 71), (2e-4, 75, 72), (4e-4, 73, 70))}}, None)["ready"]}
    want = {"start": [5e-5, 1e-4, 2e-4, 12], "low edge": ("cloudsen12", 2.5e-5, 42, "mean"), "high edge": [("kurosiwo", 4e-4, 42, "mean")], "form asked": [c(1e-4)], "tie keeps the mean": "mean",
            "side by side wins": "concat", "end": True, "chosen": ["alone_ben_lr0.0001_s42", "alone_ben_lr0.0001_s43"], "far end wins": 2.5e-5,
            "one task alone": [("cloudsen12", 1e-4, s, "mean") for s in (43, 44)], "diverged": True, "two averages": [(t, 1e-4, s, "mean") for s in (43, 44) for t in TASKS[1:]]}
    return {"ok": got == want, "ctrl": n({**base, **ku, c(1e-4): 67.4}, margin=0.0)["form"] == "concat", "differ": [k for k in want if got[k] != want[k]], "got": got}


def o8() -> dict:
    refused = False
    try:
        F.Data("test", ("cloudsen12",))
    except F.TestSplit:
        refused = True

    def shut(p):
        try:
            open(p).close()
        except F.TestSplit:
            return True
        except FileNotFoundError:
            return False
        return False
    done = {(t, lr, 42, "mean"): v for t in TASKS for lr, v in zip(GRID, (73, 75, 74))} | {("kurosiwo", 1e-4, 42, "concat"): 70} | {(t, 1e-4, s, "mean"): 75 for t in TASKS for s in (43, 44)}
    two = {k: dict.fromkeys(F.AVERAGES, v) for k, v in done.items()}
    may, runs = K.chosen(F.rule(two, "macro")), {F.run_name(*k) for k in done}
    early = []
    for d, avg in (({k: v for k, v in two.items() if k[2] != 44}, "micro"), (two, None)):          # a seed missing; BEN's average not decided
        try:
            K.chosen(F.rule(d, avg))
            early.append(False)
        except SystemExit:
            early.append(True)
    nogo = None
    if not (OUT / "GO_TEST").exists():
        try:
            K.cmd_predict(argparse.Namespace(run=may[0], split="test", expect_gpu="none"))
        except SystemExit as e:
            nogo = "its own go" in str(e)
    return {"ok": refused and all(shut(K.tok_root(t, "test") / "views.parquet") for t in TASKS[1:]) and len(set(may)) == 12 and set(may) < runs and early == [True, True] and nogo in (True, None),
            "ctrl": F.Data("val", ("cloudsen12",)) is not None and not shut(K.tok_root("cloudsen12", "val") / "views.parquet"), "may_touch_test": may, "never": sorted(runs - set(may)), "refused_without_a_go": nogo}


def names(m) -> dict:
    """What every name of a module stands for: a function's compiled code, a class's own methods, a plain constant's text (without memory addresses)."""
    import hashlib as h
    import marshal
    import re
    code = lambda f: h.sha256(marshal.dumps(f.__code__)).hexdigest()
    out = {}
    for k, v in vars(m).items():
        if hasattr(v, "__code__"):
            out[k] = code(v)
        elif isinstance(v, type):
            out[k] = v.__module__ + "." + v.__qualname__ + "".join(code(f) for _, f in sorted(vars(v).items()) if hasattr(f, "__code__"))
        elif isinstance(v, (int, float, str, tuple, list, dict)) and not k.startswith("__") or k in ("OUT", "RUNS", "OUT_TK", "TA_OUT"):
            out[k] = re.sub(r" at 0x[0-9a-f]+", "", repr(v))
    return out


def replaced() -> list:
    """The names in which the two frozen modules, as used here, differ from the same modules imported alone."""
    import inspect
    code = inspect.getsource(names) + f"\nimport json, sys\nsys.path.insert(0, {str(HERE)!r})\nimport terramind_four_tok as K\nprint(json.dumps({{'K': names(K), 'F': names(K.F)}}))"
    z = subprocess.run([sys.executable, "-c", code], env=os.environ, capture_output=True, text=True)
    assert z.returncode == 0, z.stderr[-1500:]
    alone, here = json.loads(z.stdout.splitlines()[-1]), {"K": names(K), "F": names(F)}
    return sorted(f"{m}.{k}" for m in alone for k in {*alone[m], *here[m]} if alone[m].get(k) != here[m].get(k))


def o10() -> dict:
    t, only = "cloudsen12", ["F.CODE", "F.build", "K.CODE", "K.GRID", "K.build_tk"]
    now = replaced()
    keep, F.loss_of = F.loss_of, lambda *a, **k: 0.0                          # a planted change of the training
    planted, F.loss_of = replaced(), keep
    back, tk = tiny("tk_put_back", t, more=("--encoder", "tk")), tiny("tk_itself", t, script=K.__file__)
    ours = json.loads(next((OUT / "gate_runs" / "alone").glob("runs/*/done.json")).read_text())      # O6's
    other = json.loads(next((OUT / "gate_runs" / "seed43").glob("runs/*/done.json")).read_text())
    what = ("final_sha256", "init_sha256", "seen", "train_loss", "val_loss", "val_score", "updates", "cfg")
    same = {k: back[k] == tk[k] for k in what}
    shared = {k: ours[k] == tk[k] for k in ("seen", "updates", "cfg")}
    return {"ok": now == only and all(same.values()) and all(shared.values()) and ours["code_sha256"] == CODE and tk["code_sha256"] != CODE,
            "ctrl": planted == sorted(only + ["F.loss_of"]) and ours["final_sha256"] != tk["final_sha256"] and other["seen"] != tk["seen"], "replaced": now, "with_a_planted_change": planted, "with_TerraMind-B_back": same, "with_our_encoder_the_same": shared, "tk_code": tk["code_sha256"]}


GATES = {"O1": o1, "O2": o2, "O3": o3, "O4": o4, "O5": o5, "O6": o6, "O7": o7, "O8": o8, "O10": o10}


def cmd_gate(a) -> int:
    f = OUT / "gate.json"
    for k in a.only or GATES:
        t0 = time.time()
        g = GATES[k]()
        g["seconds"] = round(time.time() - t0)
        r = json.loads(f.read_text()) if f.exists() else {}
        r = {**(r if r.get("code_sha256") == CODE else {"code_sha256": CODE}), k: g}
        F.put(f, r)
        print(k, json.dumps(g, default=float), flush=True)
    ok = [k for k in GATES if not (r.get(k, {}).get("ok") and r[k]["ctrl"])]
    print("ALL PASS" if not ok else "NOT ALL PASS: " + " ".join(ok))
    return 0 if not ok or a.only else 1


def main() -> int:
    p = argparse.ArgumentParser()
    q = p.add_subparsers(dest="cmd", required=True)
    s = q.add_parser("train")
    s.add_argument("--tasks", choices=TASKS, required=True)
    s.add_argument("--lr", type=float, required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--form", choices=("mean", "concat"), default="mean")
    s.add_argument("--smoke", choices=("cpu", "gpu", "cost"))
    s.add_argument("--expect-gpu", default="none")
    s.add_argument("--die-after", type=int, default=0)
    s.add_argument("--recompute", action="store_true", help="compute the layers a second time in the backward pass, to save memory")
    s.add_argument("--encoder", choices=("ours", "tk"), default="ours", help="tk: TerraMind-B put back, for gate O10 on the CPU only")
    for c in ("next", "chosen", "ref"):
        q.add_parser(c)
    s = q.add_parser("gate")
    s.add_argument("--only", nargs="+", choices=sorted(GATES))
    s = q.add_parser("predict")
    s.add_argument("--run", required=True)
    s.add_argument("--split", choices=("val", "test"), required=True)
    s.add_argument("--expect-gpu", required=True)
    a = p.parse_args()
    if a.cmd == "train":
        a.weights, a.miswire, a.miswire_from = None, None, None               # the frozen trainer's gate-only options, unused here
    return {"train": cmd_train, "next": F.cmd_next, "chosen": K.cmd_chosen, "ref": cmd_ref, "gate": cmd_gate, "predict": K.cmd_predict}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
