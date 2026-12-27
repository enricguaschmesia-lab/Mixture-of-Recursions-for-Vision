#!/usr/bin/env python
"""Paper C: does our network gain from finer tokens too, once it is trained the way TerraMind-B was? MM-5B, all on A100s.

    O     our pretrained decoder reading the normal block twice, 396 tokens                                   stored (terramind_ft_same_lts4.py's repeats)
    OF    the crop's four finer blocks, then the normal block, 990 tokens                                      new
    OR    the normal block four times, then the normal block, 990 tokens                                       only once OF's read has cleared the bar
    NF    TerraMind-B on the image rebuilt from the finer tokens: terramind_ft_finer.py's own run, unchanged   stored on a TITAN V, here twice more on an A100

terramind_ft_same.py and terramind_ft_same_lts4.py do the work, unchanged: the loop, crops, views and their order, decoders with their first weights, loss, length, both
saves. New here are the input and the choice to keep the layers' activations instead of computing them twice. The decoders read the last block's 196 features, as for O.
The rate is O's, 1e-4, without a search. The read and its sentences live in terramind_ft_ours_finer_read.py. The rule was written before this code (plan, Section 26).

    ref                                            CPU, `.venv`  transformers' own hidden states on 990 stored tokens, for F3
    inputs                                         CPU  the hashes of the finer tokens and of TerraMind-B's finer image, for F10 and for the other site
    gate    [--only F1 ...]                        CPU  F1-F7, F9, F10; each with a control that must fail (F8 is the read's)
    cost    --arm OF --expect-gpu CARD             20 steps on training crops, then half against full precision; nothing saved or scored
    arm     --arm OF|OR|NF                         CPU  the arm's next seed, or its runs
    train   --arm A --seed S --expect-gpu CARD     (--smoke gpu|cpu, --recompute)
    use     --run R --expect-gpu CARD              OF on the selection crops with another crop's finer blocks, and with another crop's normal block
    predict --run R --save score|loss --expect-gpu CARD       the test crops: only the runs of a finished arm
            (both: --try walks a short run through the step on 64 selection crops)
F1 the network is O's: with two normal blocks it gives O's features bit for bit, and its first weights are the stored O runs' (control: another seed's)
F2 every finer token lands in its own place and quarter in all 8 orientations, and the deal is the accuracy plan's 6.14's (controls: two blocks exchanged; the next crop's)
F3 for the 990 tokens the hidden states equal transformers' own (control: another crop's)
F4 another last finer token changes every feature the decoders read (control: another last normal token changes only the last one)
F5 at 16-bit floats the features are finite and close to those at 32 (control: the plain way overflows)
F6 with the layers computed twice or once, loss and gradients are the same (control: another batch)
F7 a run stopped after an epoch and resumed ends at the same weights (control: another seed)
F9 test maps only for a finished arm's own runs, and OR starts only when OF's read says so (control: one run short; a read that does not)
F10 NF starts from the stored first weights and sees the stored crops and images (control: the other seed's)
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

_B = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
os.environ.setdefault("TMFT_SAME_OUT", str(_B / "ours_finer"))
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np                                                                    # noqa: E402
import terramind_ft_same_lts4 as L                                                    # noqa: E402

S = L.S
FINER = HERE / "terramind_ft_finer.py"
CODE = hashlib.sha256(Path(__file__).read_bytes() + FINER.read_bytes() + L.CODE.encode()).hexdigest()
FINE = Path(os.environ.get("TMFT_FINE", "/data/enric/data/mm5b_r5f/mm5b/tok/S2L2A_fine28"))
CACHE = Path(os.environ.get("TMFT_CACHE", "/data/enric/reports/paper_c/consistency/step6/pix/cache"))
RATE, SEEDS, BLOCK = 1e-4, (42, 43), 198
NAMES = {"OF": "ours_finer_lr0.0001_s{}", "OR": "ours_longer_lr0.0001_s{}", "NF": "mm5b_finer_all_upernet_lr0.0001_fixed_s{}"}
O_START = {42: "793454f4f10db7e4", 43: "12f4adfe81f329e0"}                             # the stored O runs' first weights, both networks as the loop hashes them
NF_START = {42: "1efa9fd111908572", 43: "2721a4120ee41e30"}
RECOMPUTE, OTHER = {"on": False}, {"fine": {}, "normal": {}}                          # OTHER: view -> the view whose blocks are read instead (`use` alone)
swap_o, net_o = S.swap, S.network


# ---------------------------------------------------------------------------------------------------- input and network
def deal(fine: np.ndarray) -> np.ndarray:
    """(784,) codes of the 28 x 28 grid in raster order -> (4, 196): block 2a + b holds row 2r + a, column 2c + b for every place (r, c)."""
    return np.asarray(fine).reshape(14, 2, 14, 2).transpose(1, 3, 0, 2).reshape(4, 196)


def fine_tokens(n: int) -> np.ndarray:
    meta, tok, there = json.loads((FINE / "metadata.json").read_text()), np.load(FINE / "tokens.npy", mmap_mode="r"), np.load(FINE / "present.npy")
    if int(meta["n_views"]) != n or tok.shape != (n, 784) or tok.dtype != np.uint16 or not there.all():
        raise SystemExit(f"{FINE}: not the finer tokens of these {n} views")
    return np.array(tok)


def data(plain, arm: str):
    class Blocks(plain):
        """view -> (five blocks of codes, its labels). The last one is the crop's normal block; before it stand its finer tokens (OF) or the same block again (OR)."""

        def __init__(self, source: str = "tokens"):
            super().__init__("tokens")
            self.fine = fine_tokens(len(self.v)) if arm == "OF" else None

        def image(self, view: int) -> np.ndarray:
            v = int(view)
            own = self.x[OTHER["normal"].get(v, v)][None]
            front = deal(self.fine[OTHER["fine"].get(v, v)]) if arm == "OF" else np.repeat(own, 4, 0)
            return np.concatenate([front, own]).astype(np.int64).reshape(5, 14, 14)
    return Blocks


def network():
    import torch
    from torch.utils.checkpoint import checkpoint

    class Blocks(net_o()):
        """O's network on any number of blocks, (n, blocks, 14, 14) codes; the features are the last block's."""

        def tokens(self, x):
            b, k = x.shape[:2]
            if x.shape[2:] != (14, 14) or int(x.min()) < 0 or int(x.max()) >= 15360:
                raise ValueError(f"{tuple(x.shape)}, codes {int(x.min())} to {int(x.max())}")
            x = x.reshape(b * k, 196)
            return torch.cat([x.new_full((b * k, 1), 15360), x, x.new_full((b * k, 1), 15361)], 1).reshape(b, k * BLOCK)

        def states(self, ids, upto=None):
            x = self.embed_tokens(ids)
            f = torch.outer(torch.arange(ids.shape[1], device=x.device).float(), 1.0 / S.THETA ** (torch.arange(0, 64, 2, device=x.device).float() / 64))
            cos, sin = (g(torch.cat([f, f], -1)) for g in (torch.cos, torch.sin))
            out = [x]
            for m in self.layers:
                x = checkpoint(m, x, cos, sin, use_reentrant=False) if RECOMPUTE["on"] and torch.is_grad_enabled() else m(x, cos, sin)
                out.append(x)
            return out[:-1] + [self.norm(x)]

        def forward(self, x):
            h = self.states(self.tokens(x))
            f = [h[i][:, -197:-1] for i in S.TAKE]
            return [f[i // 3] for i in range(12)]
    return Blocks


def swap(arm: str):
    """O's encoder in the loop, on five blocks. Returns terramind_ft."""
    TF = swap_o("ours", "pretrained")
    S.network, TF.Data = network, data(TF.Data, arm)
    TF.run_name = lambda a: NAMES[arm].format(a.seed) + ("_smoke" if a.smoke else "")
    return TF


def exact(TF) -> None:
    """Importing terratorch, which every build does, lowers the precision of 32-bit products: set it back each time."""
    import torch
    build = TF.build

    def full(*x, **k):
        m = build(*x, **k)
        torch.set_float32_matmul_precision("highest")
        return m
    TF.build = full


def nf():
    """terramind_ft_finer.py itself, its files at this site. Its run goes to this arm's folder."""
    import terramind_ft as TF
    import terramind_ft_finer as FN
    FN.BASE, FN.PX.CACHE = (Path(L.SITE) if L.SITE else S.BASE), CACHE
    exact(TF)
    return FN


# ---------------------------------------------------------------------------------------------------------- the runs
def gated() -> None:
    g = json.loads((S.OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the checks have not passed on this version")


def finished(arm: str) -> dict:
    """{seed: L3 on the selection crops at the best-scoring save} of the arm's finished runs."""
    out = {}
    for s in (42, 43, 44):
        f = S.OUT / "runs" / NAMES[arm].format(s) / "done.json"
        if f.exists():
            d = json.loads(f.read_text())
            if d["diverged"] or not (d["reread_ok"] and d["wrong_image_ok"] and d["top_ok"]):
                raise SystemExit(f"STOP {d['run']}: it diverged, or its saved weights or its other-crop control failed")
            out[s] = d["miou"][str(d["top"])]["L3"]
    return out


def state(arm: str, done: dict | None = None) -> dict:
    """The arm's next seed, or its runs: 42 and 43, and 44 if those two are more than 3 points apart at L3 on the selection crops. NF repeats two stored seeds."""
    d = finished(arm) if done is None else done
    for s in SEEDS:
        if s not in d:
            return {"run": s}
    if arm != "NF" and abs(d[42] - d[43]) > S.THIRD:
        return {"seeds": [42, 43, 44], "why": "the two seeds are more than 3 points apart at L3"} if 44 in d else {"run": 44, "why": "the two seeds are more than 3 points apart at L3"}
    return {"seeds": [42, 43]}


def or_allowed() -> bool:
    f = S.OUT / "read_first.json"
    return f.exists() and json.loads(f.read_text()).get("OR_runs") is True


def runs(arm: str) -> list:
    r = state(arm)
    if "seeds" not in r:
        raise SystemExit(f"{arm} is not finished")
    return [NAMES[arm].format(s) for s in r["seeds"]]


def arm_of(run: str) -> str:
    return next(a for a, n in NAMES.items() if run.removesuffix("_smoke").rsplit("_s", 1)[0] == n.rsplit("_s", 1)[0])


def tried(a) -> bool:
    """--try walks a short run through a step on 64 selection crops, before any long run; every other call needs the checks and a real run."""
    if a.run.endswith("_smoke") != a.try_:
        raise SystemExit("a short run is only tried, and only a short run is")
    if not a.try_:
        gated()
    return a.try_


def cmd_arm(a) -> int:
    r = state(a.arm)
    print(f"--arm {a.arm} --seed {r['run']}" if "run" in r else "RUNS " + json.dumps(r))
    return 0


def cmd_train(a) -> int:
    L.here()
    if not a.smoke:
        gated()
        r = state(a.arm)
        if a.seed != r.get("run") and not (S.OUT / "runs" / NAMES[a.arm].format(a.seed)).exists():
            raise SystemExit(f"not the rule's next run: {r}")
        if a.arm == "OR" and not or_allowed():
            raise SystemExit("the longer input without finer tokens runs only once OF's read has cleared the bar")
    if a.arm == "NF":
        return nf().cmd_train(argparse.Namespace(family="finer", image=None, seed=a.seed, smoke=a.smoke, expect_gpu=a.expect_gpu))
    RECOMPUTE["on"] = a.recompute
    TF = swap(a.arm)
    rc = TF.cmd_train(argparse.Namespace(cmd="train", way="all", decoder="upernet", lr=RATE, schedule="fixed", seed=a.seed, input="tokens", levels=[1, 2, 3], smoke=a.smoke, repeat=False, die_after=a.die_after,
                                         expect_gpu=a.expect_gpu, net="ours", start="pretrained", blocks=a.arm, added_by=CODE))
    f = TF.RUNS / (NAMES[a.arm].format(a.seed) + ("_smoke" if a.smoke else "")) / "done.json"
    d = json.loads(f.read_text())
    if "layers_twice" not in d:
        TF.put(f, d | {"layers_twice": a.recompute})
    return rc


def cmd_cost(a) -> int:
    L.here()
    RECOMPUTE["on"] = a.recompute
    S.swap = lambda *_: swap(a.arm)
    limit, S.OUT = S.OUT, S.OUT / ("cost_twice" if a.recompute else "cost_once")          # S.cmd_cost's memory limit is a 12 GB card's: its verdict is taken apart here
    S.OUT.mkdir(parents=True, exist_ok=True)
    S.cmd_cost(argparse.Namespace(net="ours", start="pretrained", expect_gpu=a.expect_gpu))
    r = json.loads(next(S.OUT.glob("cost_ours_*.json")).read_text())
    S.OUT = limit
    return 0 if np.isfinite(r["loss"]).all() and r["half_against_full_precision"] < 0.05 else 1


def cmd_use(a) -> int:
    """Does OF use its finer blocks? The selection crops at the best-scoring save: as trained (the stored score again), with another crop's finer blocks before its own normal
    block, and with its own finer blocks before another crop's normal block."""
    import torch
    L.here()
    short, dev = tried(a), "cpu" if a.try_ and a.expect_gpu == "none" else "cuda"
    out = S.OUT / "use" / f"{a.run}.json"
    if out.exists():
        print("done already")
        return 0
    if arm_of(a.run) != "OF":
        raise SystemExit("only OF reads finer blocks")
    TF, d = swap("OF"), json.loads((S.OUT / "runs" / a.run / "done.json").read_text())
    import consistency_step6_read as R
    gpu, file = "cpu" if dev == "cpu" else TF.PX.card(a.expect_gpu), S.OUT / "runs" / a.run / d["top_file"]
    if TF.sha(file) != d["top_sha256"]:
        raise SystemExit("the saved weights are not the run's")
    m = TF.build("tokens", "upernet", [1, 2, 3], d["cfg"]["seed"], pretrained=False)
    torch.set_float32_matmul_precision("highest")
    m.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    m.to(dev).eval()
    D, par = TF.Data("tokens"), {k: torch.from_numpy(v.astype(np.int64)).to(dev) for k, v in TF.parents().items()}
    val = np.sort(D.v.view[D.v.split == "val"].to_numpy())
    if short:
        val = val[:: len(val) // (6 if dev == "cpu" else 64)]
    another = {int(v): int(w) for v, w in zip(val, val[R.derangement(len(val), 0)])}

    def scored() -> dict:
        cm = {k: np.zeros((TF.NCLS[int(k[1])],) * 2, np.int64) for k in m.levels}
        with torch.no_grad():
            for x, y in D.batches(val):
                y = y.to(dev).long()
                on = y > 0
                with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                    o = TF.heads(m, TF.forward(m, x.to(dev), "tokens"))
                for k, q in o.items():
                    q, lv = q.float(), int(k[1])
                    q[:, 0] = -torch.inf
                    c = TF.NCLS[lv]
                    cm[k] += torch.bincount((par[lv][y][on] - 1) * c + q.argmax(1)[on] - 1, minlength=c * c).reshape(c, c).cpu().numpy()
        return {k: TF.score(c) for k, c in cm.items()}
    r = {"run": a.run, "epoch": d["top"], "gpu": gpu, "when": TF.now(), "code_sha256": CODE, "crops": len(val), "stored": d["miou"][str(d["top"])], "as trained": scored()}
    for which, name in (("fine", "another crop's finer blocks"), ("normal", "another crop's normal block")):
        OTHER[which] = another
        r[name] = scored()
        OTHER[which] = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    TF.put(out, r)
    print(json.dumps(r), flush=True)
    return 0


def cmd_predict(a) -> int:
    L.here()
    short, arm = tried(a), arm_of(a.run)
    if not short and a.run not in runs(arm):
        raise SystemExit("test maps are written for the runs of a finished arm only")
    if arm == "NF":
        nf()                                                                          # its data class knows the finer image
        import terramind_ft as TF
    else:
        TF = swap(arm)
    import terramind_ft_read as RD
    exact(TF)
    if RD.TF is not TF or RD.OUT != S.OUT:
        raise SystemExit("the maps would go to another folder")
    return RD.cmd_predict(argparse.Namespace(run=a.run, split="val" if short else "test", save=a.save, draws=False, limit=64 if short else 0, expect_gpu=a.expect_gpu))


# --------------------------------------------------------------------------------------------------------- the gate
def picked(D, n: int = 4) -> np.ndarray:
    return np.sort(D.v.view[D.v.split == "val"].to_numpy())[[3, 500, 1000, 1700][:n]]


def cmd_ref(a) -> int:
    """`.venv`: transformers' model in the base's own ids, on four selection crops' finer and normal tokens."""
    import torch
    from transformers import LlamaForCausalLM
    import consistency_step6_pix as PX
    first, bo, eo = S.our_ids()
    view = PX.e6_dataset("val").views.view
    v = np.sort(np.asarray(view))[[3, 500, 1000, 1700]]
    x, fine = np.load(PX.TOK / "S2L2A_tok224" / "tokens.npy", mmap_mode="r"), np.load(FINE / "tokens.npy", mmap_mode="r")
    ids = torch.from_numpy(np.stack([np.concatenate([np.concatenate([[bo], first + b.astype(np.int64), [eo]]) for b in (*deal(fine[i]), x[i])]) for i in v]))
    m = LlamaForCausalLM.from_pretrained(S.N6, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    with torch.no_grad():
        h = m.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
    S.OUT.mkdir(parents=True, exist_ok=True)
    np.savez(S.OUT / "ref.npz", views=v, ids=ids.numpy(), states=np.stack([h[i][:, -197:-1].numpy() for i in S.TAKE]))
    print("ref", ids.shape, v)
    return 0


def cmd_inputs(a) -> int:
    """On the workstation only: the two files as the stored runs read them. The image must be older than TerraMind-B's stored finer runs."""
    import terramind_ft as TF
    if L.SITE:
        raise SystemExit("the hashes come from the workstation")
    image = CACHE / "T2.npy"
    first = min((S.BASE / "runs" / NAMES["NF"].format(s) / "done.json").stat().st_mtime for s in SEEDS)
    if image.stat().st_mtime > first - 3600:
        raise SystemExit("the image was written after the stored runs read it")
    r = {"T2.npy": TF.sha(image), "tokens.npy": TF.sha(FINE / "tokens.npy"), "image_written": time.strftime("%F %T", time.localtime(image.stat().st_mtime)), "when": TF.now()}
    S.OUT.mkdir(parents=True, exist_ok=True)
    TF.put(S.OUT / "inputs.json", r)
    print(json.dumps(r))
    return 0


def f1() -> dict:
    import torch
    TF = swap("OF")
    m, n = (TF.build("tokens", "upernet", (1, 2, 3), s) for s in SEEDS)
    h = {s: TF.PX.net_hash(q) for s, q in zip(SEEDS, (m, n))}
    S.network = net_o
    o = swap_o("ours", "pretrained").build("tokens", "upernet", (1, 2, 3), 42).eval()
    x = torch.randint(0, 15360, (2, 14, 14), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        f, g, five = o.encoder(x), m.eval().encoder(torch.stack([x, x], 1)), m.encoder(torch.stack([x] * 5, 1))
    return {"ok": all(torch.equal(p, q) for p, q in zip(f, g)) and all(h[s].startswith(O_START[s]) for s in SEEDS), "ctrl": not h[42].startswith(O_START[43]) and not torch.equal(five[11], f[11]),
            "first_weights": {s: v[:16] for s, v in h.items()}}


def digits(code: np.ndarray) -> np.ndarray:
    """A code's five FSQ digits (8, 8, 8, 6, 5 levels), each centred and scaled over the sample."""
    out, c = [], code.astype(np.int64)
    for n in (8, 8, 8, 6, 5):
        out.append(c % n)
        c = c // n
    d = np.stack(out, -1).astype(np.float64)
    return (d - d.mean((0, 1), keepdims=True)) / d.std((0, 1), keepdims=True)


def f2() -> dict:
    """The stored finer tokens against the stored normal ones, digit by digit: at its own place a finer token looks like the normal one more than at any turned place, and the
    finer tokens of a lower (right) half look like the normal token below (to the right) more than like the one above (to the left)."""
    import importlib.util
    TF = swap("OF")
    D = TF.Data("tokens")
    loops = np.array([[(2 * r + a) * 28 + 2 * c + b for r in range(14) for c in range(14)] for a in (0, 1) for b in (0, 1)])
    old = Path("/data/enric/reports/paper_c/consistency/step6/fine/code/eo/data/mm5b_fine_dataset.py")
    same = {"by loops": bool(np.array_equal(deal(np.arange(784)), loops))}
    if old.exists():
        spec = importlib.util.spec_from_file_location("old_fine", old)
        q = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(q)
        same["6.14's"] = bool(np.array_equal(q.deal_blocks(np.arange(784)), loops))
    tr = np.sort(D.v.view[D.v.split == "train"].to_numpy())
    k = np.array([D.k_of[int(v)] for v in tr])
    grid = lambda z: digits(z).reshape(-1, 14, 14, 5)
    corr = lambda a, b: float((a * b).mean())
    turn = lambda z, j: np.rot90(z[:, :, ::-1] if j >= 4 else z, j % 4, (1, 2))
    r = {}
    for j in range(8):
        v = tr[k == j][:: max(1, int((k == j).sum()) // 1500)][:1500]
        x = np.stack([D.image(i) for i in v]).reshape(len(v), 5, 196)
        n, f = grid(x[:, 4]), [grid(x[:, i]) for i in range(4)]
        own = [corr(q, n) for q in f]
        other = [max(corr(turn(q, i), n) for i in range(1, 8)) for q in f]
        crop = [corr(np.roll(q, 1, 0), n) for q in f]
        down = [corr(q[:, :-1], n[:, 1:]) - corr(q[:, 1:], n[:, :-1]) for q in f]       # like the one below minus like the one above
        right = [corr(q[:, :, :-1], n[:, :, 1:]) - corr(q[:, :, 1:], n[:, :, :-1]) for q in f]
        fits = lambda d, e: d[0] < 0 < d[2] and d[1] < 0 < d[3] and e[0] < 0 < e[1] and e[2] < 0 < e[3]
        r[f"orientation {j}"] = {"crops": len(v), "own place": round(min(own), 3), "best turned": round(max(other), 3), "next crop": round(max(crop), 3), "down": [round(q, 3) for q in down], "right": [round(q, 3) for q in right],
                                 "ok": min(own) > 1.5 * max(other) and min(own) > 1.5 * max(crop) and fits(down, right), "exchanged fits": fits([down[i] for i in (1, 0, 3, 2)], [right[i] for i in (1, 0, 3, 2)])}
    return {"ok": all(same.values()) and all(q["ok"] for q in r.values()) and len(r) == 8, "ctrl": not any(q["exchanged fits"] for q in r.values()) and all(q["next crop"] * 1.5 < q["own place"] for q in r.values()), "deal": same, **r}


def f3() -> dict:
    import torch
    z, TF = np.load(S.OUT / "ref.npz"), swap("OF")
    D, m = TF.Data("tokens"), TF.build("tokens", "upernet").encoder.eval()
    first, bo, eo = S.our_ids()
    x = torch.from_numpy(np.stack([D.image(v) for v in z["views"]]))
    ids = m.tokens(x)
    full = torch.tensor([*range(first, first + 15360), bo, eo])[ids].numpy()
    with torch.no_grad():
        f = m(x)
    err = lambda s: float(max(np.linalg.norm(f[j].numpy()[i] - s[q][i]) / np.linalg.norm(s[q][i]) for q, j in enumerate((2, 5, 8, 11)) for i in range(len(x))))
    e, c = err(z["states"]), err(np.roll(z["states"], 1, 1))
    return {"ok": e < 1e-4 and np.array_equal(full, z["ids"]), "ctrl": c > 100 * max(e, 1e-6), "error": e, "another_crop": c, "tokens": int(ids.shape[1])}


def f4() -> dict:
    import torch
    m = swap("OF").build("tokens", "upernet").encoder.eval().double()                 # 64-bit floats: a small change must not drown in rounding
    x = torch.randint(0, 15360, (1, 5, 14, 14), generator=torch.Generator().manual_seed(0))

    def feats(q):
        with torch.no_grad():
            f = m(q)
        return torch.stack([f[j][0] for j in (2, 5, 8, 11)])
    base, r = feats(x), {}
    for b, name in ((3, "last finer token"), (4, "last normal token")):
        q = x.clone()
        q[0, b, 13, 13] = (q[0, b, 13, 13] + 1) % 15360
        r[name] = (feats(q) - base).norm(dim=-1) / base.norm(dim=-1).mean(1, keepdim=True)
    a, c = r["last finer token"], r["last normal token"]
    return {"ok": float(a.min()) > 1e-12, "ctrl": float(c[:, :195].max()) == 0.0 and float(c[:, 195].min()) > 1e-5, "smallest_change_by_depth": a.min(1).values.tolist(), "median_change_by_depth": a.median(1).values.tolist()}


def f5() -> dict:
    import torch
    z, TF = np.load(S.OUT / "ref.npz"), swap("OF")
    D, m = TF.Data("tokens"), TF.build("tokens", "upernet").encoder.eval()
    x = torch.from_numpy(D.image(z["views"][0])[None])
    with torch.no_grad():
        full = m(x)
        with torch.autocast("cpu", dtype=torch.float16):
            half = m(x)
    e = max(float((h.float() - f).norm() / f.norm()) for h, f in zip(half, full))
    S.network = net_o
    g = S.g4()
    return {"ok": all(bool(torch.isfinite(h).all()) for h in half) and e < 0.05 and g["ok"], "ctrl": g["ctrl"], "error": e, "planted": g}


def f6() -> dict:
    import torch
    import torch.nn.functional as F
    TF = swap("OF")
    D = TF.Data("tokens")
    v = np.sort(D.v.view[D.v.split == "train"].to_numpy())
    par = {k: torch.from_numpy(p.astype(np.int64)) for k, p in TF.parents().items()}

    def grads(on: bool, at: int):
        RECOMPUTE["on"] = on
        m = TF.build("tokens", "upernet", (3,)).train()                               # one decoder: three need more than 8 GB here, and only the encoder's layers are computed twice
        x, y = next(D.batches(v[at:at + 2], bs=2))
        torch.manual_seed(0)
        o = TF.heads(m, TF.forward(m, x, "tokens"))
        l = sum(F.cross_entropy(q.float(), par[int(k[1])][y.long()], ignore_index=0) for k, q in o.items()) / len(o)
        l.backward()
        RECOMPUTE["on"] = False
        return float(l), torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
    (la, a), (lb, b), (lc, c) = grads(False, 0), grads(True, 0), grads(False, 500)
    return {"ok": la == lb and float((a - b).abs().max()) < 1e-6, "ctrl": lc != la and float((a - c).abs().max()) > 1e-4, "loss": [la, lb, lc], "largest_difference": float((a - b).abs().max()), "another_batch": float((a - c).abs().max())}


def tiny(tag: str, *args, resume: bool = False) -> dict:
    import shutil
    import subprocess
    d = S.OUT / "gate_smoke" / tag
    if d.exists():
        shutil.rmtree(d)                                                              # this gate's own folder
    env = {**os.environ, "TMFT_SAME_OUT": str(d), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2"), "CUDA_VISIBLE_DEVICES": ""}
    env.pop("TMFT_OUT", None)
    go = lambda *x: subprocess.run([sys.executable, __file__, "train", "--arm", "OF", *args, "--smoke", "cpu", "--expect-gpu", "none", *x], env=env, capture_output=True, text=True)
    if resume:
        z = go("--die-after", "1")
        assert z.returncode == 9, z.stderr[-3000:]
    z = go()
    if z.returncode or (resume and "resumed after epoch 1" not in z.stdout):
        raise SystemExit(f"{tag}: rc {z.returncode}\n{z.stdout[-1000:]}\n{z.stderr[-3000:]}")
    r = json.loads(next((d / "runs").glob("*/done.json")).read_text())
    shutil.rmtree(d)
    return r


def f7() -> dict:
    a, b, c = tiny("whole", "--seed", "42"), tiny("resumed", "--seed", "42", "--recompute", resume=True), tiny("other_seed", "--seed", "43")
    h = [x["last_weights_sha256"] for x in (a, b, c)]
    import consistency_step6_pix as PX
    import hashlib as H
    first = lambda tr: H.sha256(np.asarray([tr.view_at(i, 0) for i in range(PX.E * PX.BATCH)], np.int64).tobytes()).hexdigest()
    seen = {s: first(PX.e6_dataset("train", s)) for s in SEEDS}
    return {"ok": h[0] == h[1] and all(x["encoder_moved"] and not x["diverged"] for x in (a, b, c)) and a["init_sha256"].startswith(O_START[42]) and a["views"]["0"] == seen[42] and b["layers_twice"] and not a["layers_twice"],
            "ctrl": h[2] != h[0] and a["views"]["0"] != seen[43], "run": a["run"], "blocks": a["cfg"]["blocks"], "main_memory_GB": max(x["main_memory_GB"] for x in (a, b, c))}


def f9() -> dict:
    import tempfile
    keep, got = S.OUT, {}

    def ask(run: str):
        try:
            return run in runs(arm_of(run))
        except SystemExit:
            return "stops"
    try:
        for case, l3 in (("one run short", {42: 30}), ("finished", {42: 30, 43: 31}), ("a third asked", {42: 30, 43: 33.5}), ("a third there", {42: 30, 43: 33.5, 44: 31})):
            with tempfile.TemporaryDirectory() as t:
                S.OUT = Path(t)
                for s, v in l3.items():
                    d = S.OUT / "runs" / NAMES["OF"].format(s)
                    d.mkdir(parents=True)
                    (d / "done.json").write_text(json.dumps({"run": d.name, "diverged": None, "reread_ok": True, "wrong_image_ok": True, "top_ok": True, "top": 1, "miou": {"1": {"L1": 1, "L2": 1, "L3": v}}}))
                got[case] = [state("OF").get("run"), *(ask(NAMES["OF"].format(s)) for s in (42, 43, 44)), ask(NAMES["OR"].format(42))]
                reads = [or_allowed()]
                for x in ({"OR_runs": False}, {"OR_runs": True}):
                    (S.OUT / "read_first.json").write_text(json.dumps(x))
                    reads.append(or_allowed())
                got[case + ", OR"] = reads
    finally:
        S.OUT = keep
    want = {"one run short": [43, "stops", "stops", "stops", "stops"], "finished": [None, True, True, False, "stops"], "a third asked": [44, "stops", "stops", "stops", "stops"], "a third there": [None, True, True, True, "stops"]}
    refused = []
    for x in (NAMES["OF"].format(42), NAMES["OR"].format(42)):
        try:
            refused.append(x in runs(arm_of(x)))
        except SystemExit:
            refused.append("stops")
    return {"ok": all(got[k] == v for k, v in want.items()) and all(v == [False, False, True] for k, v in got.items() if k.endswith("OR")) and [arm_of(NAMES[a].format(43)) for a in NAMES] == list(NAMES),
            "ctrl": got["one run short"] != got["finished"], "got": got, "now": refused}


def f10() -> dict:
    FN = nf()
    import terramind_ft as TF
    h = {s: TF.PX.net_hash(TF.build("finer", "upernet", [1, 2, 3], s)) for s in SEEDS}
    old = {s: json.loads(((Path(L.SITE) / "recorded" / f"nf_{s}.json") if L.SITE else (S.BASE / "runs" / NAMES["NF"].format(s) / "done.json")).read_text()) for s in SEEDS}
    first = lambda tr: hashlib.sha256(np.asarray([tr.view_at(i, 0) for i in range(TF.E * TF.BATCH)], np.int64).tobytes()).hexdigest()
    seen = {s: first(TF.PX.e6_dataset("train", s)) for s in SEEDS}
    want = json.loads((S.OUT / "inputs.json").read_text())["T2.npy"]                  # written on the workstation, from the file that the stored runs read
    image = hashlib.sha256()
    with open(CACHE / "T2.npy", "rb") as f:
        while b := f.read(1 << 24):
            image.update(b)
    g = json.loads((FN.BASE / "finer_gate.json").read_text())
    return {"ok": all(h[s] == old[s]["init_sha256"] and h[s].startswith(NF_START[s]) and seen[s] == old[s]["views"]["0"] for s in SEEDS) and image.hexdigest() == want and g["ok"] and g["code_sha256"] == FN.CODE and old[42]["cfg"]["added_by"] == FN.CODE,
            "ctrl": h[42] != old[43]["init_sha256"] and seen[42] != old[43]["views"]["0"], "first_weights": {s: v[:16] for s, v in h.items()}, "image": image.hexdigest()[:16], "script": FN.CODE[:16]}


GATES = {"F1": f1, "F2": f2, "F3": f3, "F4": f4, "F5": f5, "F6": f6, "F7": f7, "F9": f9, "F10": f10}


def cmd_gate(a) -> int:
    import subprocess
    import torch
    if len(a.only or GATES) > 1:                                                      # one check a process: each swaps parts of the loop, and memory stays small
        return max(subprocess.run([sys.executable, __file__, "gate", "--only", k]).returncode for k in a.only or GATES)
    L.here()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    f = S.OUT / "gate.json"
    for k in a.only:
        t = time.time()
        r = json.loads(json.dumps(GATES[k](), default=str))
        res = json.loads(f.read_text()) if f.exists() else {}
        res = {**(res if res.get("code_sha256") == CODE else {"code_sha256": CODE}), k: r | {"seconds": round(time.time() - t)}}
        left = [q for q in GATES if not (res.get(q, {}).get("ok") and res[q].get("ctrl"))]
        import terramind_ft as TF
        TF.put(f, res | {"when": TF.now(), "where": "lts4" if L.SITE else "workstation", "ok": not left})
        print(k, json.dumps(r), f"{time.time() - t:.0f} s", flush=True)
    print("gate", "PASS" if not left else f"not passed yet: {', '.join(left)}")
    return 0 if all(res[k]["ok"] and res[k]["ctrl"] for k in a.only) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("ref", "inputs", "gate", "cost", "arm", "train", "use", "predict")}
    for n in ("cost", "train", "use", "predict"):
        p[n].add_argument("--expect-gpu", required=True)
    for n in ("cost", "arm", "train"):
        p[n].add_argument("--arm", choices=tuple(NAMES), required=True)
    for n in ("cost", "train"):
        p[n].add_argument("--recompute", action="store_true", help="compute the layers a second time in the backward pass, to save memory")
    p["gate"].add_argument("--only", nargs="+", choices=tuple(GATES))
    p["train"].add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    p["train"].add_argument("--smoke", choices=("cpu", "gpu"))
    p["train"].add_argument("--die-after", type=int, default=0)
    for n in ("use", "predict"):
        p[n].add_argument("--run", required=True)
        p[n].add_argument("--try", dest="try_", action="store_true")
    p["predict"].add_argument("--save", choices=("score", "loss"), required=True)
    a = ap.parse_args()
    return {"ref": cmd_ref, "inputs": cmd_inputs, "gate": cmd_gate, "cost": cmd_cost, "arm": cmd_arm, "train": cmd_train, "use": cmd_use, "predict": cmd_predict}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
