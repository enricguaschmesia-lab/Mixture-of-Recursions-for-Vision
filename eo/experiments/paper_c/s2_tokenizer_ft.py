#!/usr/bin/env python
"""Does fine-tuning TerraMind's S2L2A tokenizer on MM-5B's training crops give codes from which a network reads better maps? (`mor` env)

Two arms: `new` trains the encoder and the diffusion decoder; `same` trains the decoder alone, on the stored codes (the control).
TerraMind (terramind_ft.py, its rebuilt-image arm, unchanged) then reads each arm's rebuilt images.

    train --arm new|same --seed S [--lr X --pilot]   GPU  one fine-tune, resumable at each epoch
    measure                                           GPU  seed 42: the error of the average of 4 rebuilds on 894 selection crops
    rebuild --arm A --seed S                          GPU  all 15,293 crops, as the known rebuilt image was made; resumable
    next                                              CPU  the next unit's line for the chain, or STOP / DONE
    known                                             CPU  the known rebuilt image's error on training, selection and test crops
    read                                              CPU  the verdict on the test crops
    check [--only C1,..]                                   C1-C11 below; C2-C7 and C11 need the card
    time --bs B                                       GPU  memory and seconds a step
Everything goes under S2FT_OUT.

CHECKS, each with a control that must fail
C1  only training crops are fine-tuned on (control: a selection crop planted)
C2  the stored codes of a turned crop are the codes of the image we feed, >= 99.9% (control: the next crop's)
C3  released weights: our loss at the highest noise is the known one-step error, 0.1623 +- 0.002 on 64 crops (control: another crop's codes)
C4  `same` moves the decoder and no bit of the encoder; `new` moves both (control: each arm read as the other)
C5  released weights through our rebuild give the stored images bit for bit (control: another noise seed)
C6  a run stopped and resumed ends on an unbroken one's weights, bit for bit (controls: a resume that forgets the optimizer's state; another seed)
C7  on 32 crops alone the rebuild error falls by >= 5% (control: learning rate 0)
C8  from our folder and through s2_tokenizer_tm.py, TerraMind gets the known images, starting weights, crops and first loss (control:
    another image); the stored last epoch is the last epoch (its trained weights are not compared: they do not repeat on a card)
C9  our scoring gives the pixel U-Net's stored read (control: its maps one crop over)
C11 a rebuild stopped and resumed gives the same images bit for bit (control: the other arm's); the early measure runs on fine-tuned weights, and on a second seed only after a near miss
C10 every branch of the verdict, the early stop and the choice of the rate, on made-up numbers (control: a wrong bar)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "eo"), str(Path(__file__).resolve().parent)]
sys.path.insert(1, str(REPO / "eo" / "scripts"))
import consistency_step6_pix as PX                                                   # noqa: E402
import terramind_ft as TF                                                            # noqa: E402

OUT = Path(os.environ.get("S2FT_OUT", "/data/enric/reports/paper_c/s2_tokenizer/ft"))
RUNS, TM = OUT / "runs", OUT / "tm"
PIX = Path("/data/enric/reports/paper_c/consistency/step6/pix")                       # the known images and records, read only
TMFT = Path(os.environ.get("S2FT_TMFT", "/data/enric/reports/paper_c/consistency/tmft"))        # point 3's runs, read only
TMCODE = Path("/data/enric/reports/paper_c/consistency/tmft/code7")
LIMIT, DIE = int(os.environ.get("S2FT_LIMIT", 0)), int(os.environ.get("S2FT_DIE_AFTER_BATCH", 0))      # C11's short runs only
TMRUN = "mm5b_rebuilt_all_upernet_lr0.0001_fixed_s{}"
TMARGS = "--way all --decoder upernet --lr 0.0001 --schedule fixed --input rebuilt --seed {}"
ARMS, SEEDS = ("new", "same"), (42, 43)
DECIDE, SAVES = ("score", "last"), ("score", "last", "loss")                         # the lowest-loss save is printed, it decides nothing
RATES, EPOCHS, PILOT, WARM = (1e-5, 3e-5, 1e-4), 10, 2, 0.5
BATCH = int(os.environ.get("S2FT_BATCH", 16))
WD, BETAS, CLIP, EMA, DRAWS, STEPS = 0.05, (0.9, 0.99), 1.0, 0.999, 4, 10
EARLY, NEAR, BAR, VOID, VOID_RELEASED = 0.10, 0.05, 3.0, 0.05, 0.10
now, sha, put = PX.now, PX.sha, PX.put
CODE = sha(__file__)
load = lambda p: json.loads(Path(p).read_text())


# --------------------------------------------------------------------------------------------------- the data
class Crops:
    """The crops in cache order (`row`), their images and, for each stored orientation, their codes."""

    def __init__(self):
        self.v, self.c = PX.crops()
        row_of, _ = PX.maps_of(self.v, self.c)
        self.view = np.full((len(self.c), 8), -1, np.int64)
        self.view[[row_of[w] for w in self.v.view], self.v.k.to_numpy()] = self.v.view.to_numpy()
        self.x = TF.Rows(PIX / "cache" / "P.npy")
        self.codes = np.load(PX.TOK / "S2L2A_tok224" / "tokens.npy", mmap_mode="r")
        self.rows = {s: np.sort(self.c.row[self.c.split == s].to_numpy()) for s in ("train", "val", "test")}

    def image(self, row, k=0):
        from eo.geobench.s2 import dihedral
        return dihedral(self.x[row], int(k))

    def code(self, rows, ks=0):
        w = self.view[rows, ks]
        if (w < 0).any():
            raise SystemExit("an orientation without stored codes")
        return np.stack([self.codes[i] for i in w]).astype(np.int64).reshape(-1, 14, 14)

    def stack(self, rows, ks=None):
        import torch
        return torch.from_numpy(np.stack([self.image(r, 0 if ks is None else ks[i]) for i, r in enumerate(rows)]))


def only_training(rows, c) -> None:
    if not set(map(int, rows)) <= set(c.row[c.split == "train"].astype(int)):
        raise SystemExit("a selection or test crop among the fine-tuning's crops")


def draw(rows, seed: int, epoch: int):
    """The epoch's order of the crops and the orientation of each: the same for both arms."""
    g = np.random.default_rng([seed, epoch])
    return g.permutation(rows), g.integers(0, 8, len(rows))


def ahead(jobs, fn, n: int = 3):
    """fn over jobs in order, a few ahead, in threads."""
    with ThreadPoolExecutor(n) as ex:
        q, it = [], iter(jobs)
        for j in it:
            q.append(ex.submit(fn, j))
            if len(q) > n:
                yield q.pop(0).result()
        while q:
            yield q.pop(0).result()


# ---------------------------------------------------------------------------------------------- the tokenizer
def tokenizer(device: str):
    import torch
    from terramesh_tok import tokenizers as T
    sys.path.insert(0, str(REPO / "eo" / "experiments" / "tokenizer_contract"))
    import clamp_test as CT
    tok = T.build("S2L2A", device)
    torch.set_float32_matmul_precision("highest")
    return tok, CT.scheduler_like(tok, **CT.VARIANTS["noclip"])


def parts(tok) -> dict:
    """The tokenizer's own tensors by role."""
    p = {"encoder": {}, "decoder": {}}
    for n, q in tok.state_dict().items():
        p["decoder" if n.startswith("decoder.") else "encoder"][n] = q
    return p


def part_hash(tok) -> dict:
    out = {}
    for k, d in parts(tok).items():
        h = hashlib.sha256()
        for n in sorted(d):
            h.update(n.encode()), h.update(d[n].detach().cpu().numpy().tobytes())
        out[k] = h.hexdigest()
    return out


def rebuild(tok, sched, codes: np.ndarray, index: int) -> np.ndarray:
    """consistency_step6_pix.decode_batch on the tokenizer's own device: at most 32 grids, padded with the first, noise by index."""
    import torch
    n, dev = len(codes), next(tok.parameters()).device
    c = np.concatenate([codes, np.repeat(codes[:1], 32 - n, 0)]) if n < 32 and dev.type == "cuda" else codes
    torch.manual_seed(index)
    with torch.no_grad():
        o = tok.decode_tokens(torch.from_numpy(c.astype(np.int64)).to(dev).view(-1, 14, 14), timesteps=STEPS, scheduler=sched)
    o = o.float()[:n, PX.ten_index()].cpu().numpy()
    if not np.isfinite(o).all():
        raise SystemExit(f"batch {index}: non-finite pixels")
    return o


def encode(tok, x10) -> np.ndarray:
    """(n, 10, 224, 224) images -> (n, 14, 14) codes, at the recorded batch of 32."""
    import torch
    from tokenize_geobench import encode_fixed
    dev = next(tok.parameters()).device
    x = TF.fill12(x10.to(dev))
    if dev.type == "cpu":
        with torch.no_grad():
            return tok.tokenize(x).numpy().astype(np.int64)
    return encode_fixed(tok, x).astype(np.int64).reshape(-1, 14, 14)


def rmse(a, b) -> np.ndarray:
    return np.sqrt(((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2).mean((1, 2, 3)))


def errors(tok, sched, D: Crops, rows, arm: str, draws: int = 1, base: int = 0):
    """Each crop's error of the average of `draws` rebuilds; and the codes used."""
    tok.eval()
    out, used = [], []
    for b in range(-(-len(rows) // 32)):
        r = rows[b * 32:(b + 1) * 32]
        x = D.stack(r)
        c = encode(tok, x) if arm == "new" else D.code(r)
        used.append(c)
        out.append(rmse(sum(rebuild(tok, sched, c, 100000 * d + base + b) for d in range(draws)) / draws, x.numpy()))
    return np.concatenate(out), np.concatenate(used)


# ----------------------------------------------------------------------------------------------- the fine-tuning
def factor(step: int, per_epoch: int, epochs: int) -> float:
    w, n = max(1, int(WARM * per_epoch)), per_epoch * epochs
    return (step + 1) / w if step < w else 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, n - w)))


def name(arm, seed, lr=None) -> str:
    return f"{arm}_s{seed}" + (f"_pilot_{lr:g}" if lr is not None else "")


def cmd_train(a) -> int:
    import torch
    dev = "cpu" if a.tiny == "cpu" else "cuda"
    gpu = "cpu" if dev == "cpu" else PX.card(a.expect_gpu)
    if os.environ.get("S2FT_EXACT"):                                          # C6 only: slower kernels that repeat themselves, or an error where there are none
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False), torch.backends.cuda.enable_mem_efficient_sdp(False)
        interp = torch.nn.functional.interpolate                              # the position table's bicubic resize has no such kernel: on the processor

        def resize(x, *y, **k):
            return interp(x.cpu(), *y, **k).to(x.device) if k.get("mode") == "bicubic" else interp(x, *y, **k)
        torch.nn.functional.interpolate = resize
    if a.pilot:
        lr = a.lr
    else:
        lr = a.lr if a.tiny else pick_rate(a.arm, pilots(a.arm))["rate"]
    rd = RUNS / name(a.arm, a.seed, lr if a.pilot else None)
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "done.json").exists():
        print("done already")
        return 0
    D = Crops()
    rows, quick, bs = D.rows["train"], D.rows["val"][::7], BATCH
    epochs = PILOT if a.pilot else EPOCHS
    if a.tiny:
        rows, quick, epochs, bs = rows[:: len(rows) // a.crops][:a.crops], quick[:2 if dev == "cpu" else 32], a.epochs, a.bs
        if a.on_itself:
            quick, rows = rows, np.tile(rows, 16)                                 # 64 steps an epoch
    only_training(rows, D.c)
    tok, sched = tokenizer(dev)
    start = part_hash(tok)
    train = {n: p for n, p in tok.named_parameters() if a.arm == "new" or n.startswith("decoder.")}
    for p in train.values():
        p.requires_grad_(True)
    ps = list(train.values())
    ema = [p.detach().clone() for p in ps]
    opt = torch.optim.AdamW(ps, lr=lr, betas=BETAS, weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    per = len(rows) // bs
    cfg = {"arm": a.arm, "seed": a.seed, "lr": lr, "epochs": epochs, "batch": bs, "steps_an_epoch": per, "tiny": a.tiny, "crops": len(rows)}
    S = {"epoch": 0, "train_loss": {}, "error": {}, "best": None, "skipped": 0, "seconds": 0.0}
    ck = rd / "last.pt"
    if ck.exists():
        z = torch.load(ck, map_location=dev, weights_only=False, mmap=True)
        if z["cfg"] != cfg or z["code"] != CODE or z["start"] != start:
            raise SystemExit("last.pt is another setting's or version's")
        with torch.no_grad():
            for p, q in zip(ps, z["model"]):
                p.copy_(q)
            for p, q in zip(ema, z["ema"]):
                p.copy_(q)
        if not (a.tiny and os.environ.get("S2FT_FORGET")):                    # C6's control: a resume that loses the optimizer's state
            opt.load_state_dict(z["opt"])
        scaler.load_state_dict(z["scaler"])
        S = z["S"]
        del z
        if dev == "cuda":
            torch.cuda.empty_cache()                                          # the save was read onto the card
        print(f"resumed after epoch {S['epoch']}", flush=True)

    def swap():                                                               # the running average takes the weights' place, and back
        with torch.no_grad():
            for p, q in zip(ps, ema):
                t = p.data.clone()
                p.data.copy_(q), q.copy_(t)

    def save(p: Path, d: dict):
        torch.save(d, p.with_suffix(".tmp"))
        os.replace(p.with_suffix(".tmp"), p)

    if "0" not in S["error"]:
        S["error"]["0"] = float(errors(tok, sched, D, quick, a.arm)[0].mean())
        print(f"released weights: error {S['error']['0']:.4f} on {len(quick)} crops", flush=True)
    T, bad, diverged = tok.num_train_timesteps, 0, False
    while S["epoch"] < epochs and not diverged:
        e, t0 = S["epoch"], time.time()
        order, ks = draw(rows, a.seed, e)
        jobs = [(order[i * bs:(i + 1) * bs], ks[i * bs:(i + 1) * bs]) for i in range(per)]
        torch.manual_seed(1000 * a.seed + e)
        if dev == "cuda":
            torch.cuda.manual_seed_all(1000 * a.seed + e)
        gen = torch.Generator(dev).manual_seed(1000 * a.seed + e)
        tok.train()
        tot = n = 0
        for j, (x10, codes) in enumerate(ahead(jobs, lambda q: (D.stack(*q), D.code(*q) if a.arm == "same" else None))):
            for g in opt.param_groups:
                g["lr"] = lr * factor(e * per + j, per, epochs)
            x = TF.fill12(x10.to(dev, non_blocking=True))
            t = torch.randint(0, T, (len(x),), device=dev, generator=gen)
            z = tok.noise_scheduler.add_noise(x, torch.randn(x.shape, device=dev, generator=gen), t)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                if a.arm == "new":
                    o, _ = tok.train_forward(x, z, t)
                else:
                    o = tok.decoder(z, t, tok.tokens_to_embedding(torch.from_numpy(codes).to(dev)), cond_mask=None, orig_res=None)
            loss = ((o.float() - x) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(ps, CLIP))
            scaler.step(opt)
            scaler.update()
            l = float(loss.detach())
            fine = math.isfinite(gn) and math.isfinite(l)
            S["skipped"] += int(not fine)
            bad = 0 if fine else bad + 1
            if fine:
                torch._foreach_lerp_(ema, [p.detach() for p in ps], 1 - EMA if not a.on_itself else 0.05)
                tot, n = tot + l, n + 1
            if bad >= 30:
                diverged = True
                break
            if j % 100 == 0:
                print(f"  epoch {e + 1} step {j}/{per} loss {l:.4f} grad {gn:.2f}", flush=True)
        opt.zero_grad(set_to_none=True)
        if diverged:
            break
        swap()
        err, used = errors(tok, sched, D, quick, a.arm)
        S["epoch"] = ep = e + 1
        S["error"][str(ep)], S["train_loss"][str(ep)] = float(err.mean()), tot / max(n, 1)
        S["seconds"] += time.time() - t0
        if S["best"] is None or S["error"][str(ep)] < S["best"]["error"]:
            S["best"] = {"epoch": ep, "error": S["error"][str(ep)], "codes_used": int(len(np.unique(used)))}
            save(rd / "best.pt", {k: v for k, v in tok.state_dict().items()})
        swap()
        if not a.on_itself:
            save(ck, {"model": [p.detach() for p in ps], "ema": ema, "opt": opt.state_dict(), "scaler": scaler.state_dict(), "S": S, "cfg": cfg, "code": CODE, "start": start})
        print(f"epoch {ep}: train {S['train_loss'][str(ep)]:.4f} error {S['error'][str(ep)]:.4f} best epoch {S['best']['epoch']} skipped {S['skipped']} "
              f"{time.time() - t0:.0f} s, main memory {TF.own()} GB", flush=True)
        if a.die_after == ep:
            os._exit(9)
    r = {"when": now(), "gpu": gpu, "cfg": cfg, "code_sha256": CODE, "diverged": diverged, "start": start, **S,
         "card_memory_GB": None if dev == "cpu" else round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}
    if a.tiny:                                                                # the weights and their average as the last epoch left them
        h = hashlib.sha256()
        for q in (*ps, *ema):
            h.update(q.detach().cpu().numpy().tobytes())
        r["last"] = h.hexdigest()
    if not diverged:
        tok.load_state_dict(torch.load(rd / "best.pt", map_location=dev, weights_only=True, mmap=True))
        r |= {"best_sha256": sha(rd / "best.pt"), "end": part_hash(tok)}
        r["moved"] = {k: r["end"][k] != start[k] for k in start}
        if r["moved"] != {"encoder": a.arm == "new", "decoder": True} and not (a.tiny and lr == 0):
            raise SystemExit(f"{a.arm}: the wrong parts moved: {r['moved']}")
    put(rd / "done.json", r)
    if ck.exists():
        ck.unlink()                                                           # our own optimizer state, no longer needed
    if a.pilot and (rd / "best.pt").exists():
        (rd / "best.pt").unlink()                                             # a pilot only ranks the rates
    print(json.dumps({k: r.get(k) for k in ("cfg", "best", "diverged", "seconds", "card_memory_GB")}), flush=True)
    return 0


def pilots(arm: str) -> dict:
    out = {}
    for p in RUNS.glob(f"{arm}_s42_pilot_*/done.json"):
        d = load(p)
        out[d["cfg"]["lr"]] = math.inf if d["diverged"] else d["best"]["error"]
    return out


def pick_rate(arm: str, done: dict) -> dict:
    """{"run": rate} for the next pilot, or {"rate": the choice}. Three rates; one more beyond an end that wins, once."""
    for r in RATES:
        if r not in done:
            return {"run": r}
    tried = [r for r in RATES]
    best = min(tried, key=lambda r: done[r])
    if best in (RATES[0], RATES[-1]):
        far = float(f"{best / 3 if best == RATES[0] else best * 3:.3g}")
        if far not in done:
            return {"run": far}
        tried.append(far)
    best = min(tried, key=lambda r: done[r])
    if not math.isfinite(done[best]):
        raise SystemExit(f"{arm}: every rate diverged")
    return {"rate": best, "errors": {f"{r:g}": done[r] for r in sorted(done)}}


def tuned(arm: str, seed: int, device: str = "cuda"):
    """An arm's kept weights in the tokenizer."""
    import torch
    rd = RUNS / name(arm, seed)
    d = load(rd / "done.json")
    if d["diverged"] or sha(rd / "best.pt") != d["best_sha256"]:
        raise SystemExit(f"{rd.name}: no usable weights")
    tok, sched = tokenizer(device)
    tok.load_state_dict(torch.load(rd / "best.pt", map_location=device, weights_only=True, mmap=True))
    return tok, sched, d["best_sha256"]


# ------------------------------------------------------------------------------------- the early stop and the images
def cmd_measure(a) -> int:
    """The early stop. Seed 42 decides alone unless it is a near miss (a gain of at least 5% but under 10%); then seed 43 is measured too and the mean decides."""
    import torch
    first = OUT / "early_s42.json"
    if a.seed != 42 and (a.seed != 43 or not first.exists() or load(first)["go_on"] is not None):
        raise SystemExit("seed 43 is measured only after a near miss at seed 42")
    gpu, D = PX.card(a.expect_gpu), Crops()
    rows = D.rows["val"][::2][:LIMIT or None]
    d = OUT / "measure"
    d.mkdir(parents=True, exist_ok=True)
    e = {}
    for arm in ("same", "new", "released"):
        f = d / (f"{arm}.npy" if arm == "released" else f"{arm}_s{a.seed}.npy")
        if not f.exists():
            tok, sched = tokenizer("cuda") if arm == "released" else tuned(arm, a.seed)[:2]
            np.save(d / "tmp.npy", errors(tok, sched, D, rows, arm, DRAWS)[0])
            os.replace(d / "tmp.npy", f)
            del tok
            torch.cuda.empty_cache()
        e[arm] = np.load(f)
        print(f"{arm}: {e[arm].mean():.4f}", flush=True)
    sc = D.c.scene.to_numpy()[rows]
    names, g = sorted(set(sc)), np.random.default_rng(0)                      # the same scenes are drawn for both seeds
    w = np.stack([np.bincount(g.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(10000)])
    by = lambda x: w @ np.array([[x[sc == s].sum(), (sc == s).sum()] for s in names])

    def reps(seed):
        N, M = (by(np.load(d / f"{k}_s{seed}.npy")) for k in ARMS)
        return 1 - (N[:, 0] / N[:, 1]) / (M[:, 0] / M[:, 1])
    ci = lambda x: np.percentile(x, [2.5, 97.5]).tolist()
    gain = 1 - float(e["new"].mean()) / float(e["same"].mean())
    r = {"when": now(), "gpu": gpu, "code_sha256": CODE, "seed": a.seed, "gain_ci_over_scenes": ci(reps(a.seed)), "crops": len(rows), "scenes": len(names), "error": {k: float(x.mean()) for k, x in e.items()},
         "gain_by_scene": {s: float(1 - e["new"][sc == s].mean() / e["same"][sc == s].mean()) for s in names}}
    r |= early(gain) if a.seed == 42 else {"mean_gain_ci_over_scenes": ci((reps(42) + reps(43)) / 2)} | early(load(first)["gains"][0], gain)
    if r["go_on"] is not None:                                                # the decision first: a stop between the two saves must not lose it
        put(OUT / "early.json", r)
    if a.seed == 42:
        put(first, r)
    print(json.dumps(r, indent=1), flush=True)
    return 0


def planned(first=None, final=None, tuned43=False) -> str:
    """C10: the unit the real queue names next, after seed 42's fine-tunes, for a planted early_s42.json and early.json ("" = the queue ends)."""
    import tempfile
    was = {k: globals()[k] for k in ("OUT", "RUNS", "TM")}
    with tempfile.TemporaryDirectory() as t:
        globals().update(OUT=Path(t), RUNS=Path(t) / "runs", TM=Path(t) / "tm")
        try:
            for arm in ARMS:
                for r, e in zip(RATES, (3, 1, 2)):
                    put_deep(RUNS / name(arm, 42, r) / "done.json", {"cfg": {"lr": r}, "diverged": False, "best": {"error": e}})
                for s in (42, 43) if tuned43 else (42,):
                    put_deep(RUNS / name(arm, s) / "done.json", {"diverged": False})
            for f, x in (("early_s42", first), ("early", final)):
                if x is not None:
                    put_deep(OUT / f"{f}.json", {"go_on": None if x == "near" else x == "go"})
            return next((n for n, _, done, *_ in units() if not done), "")
        finally:
            globals().update(was)


def put_deep(p: Path, d: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    put(p, d)


def early(g42: float, g43: float | None = None, bar: float = EARLY, near: float = NEAR) -> dict:
    """go_on: True, False, or None (a near miss: seed 43 has to be measured)."""
    gains = [g42] if g43 is None else [g42, g43]
    g, eps = sum(gains) / len(gains), 1e-12
    on = True if g >= bar - eps else None if g43 is None and g >= near - eps else False

    def pc(x):                                                                # one decimal, or as many as keep it from reading as a bar it does not sit on
        n = 1
        while n < 9 and any(abs(x - b) > eps and round(100 * x, n) == round(100 * b, n) for b in (bar, near)):
            n += 1
        return f"{-100 * x:+.{n}f}%"
    said = f"{pc(g42)} (seed 42)" if g43 is None else f"{pc(g)} on average (seed 42 {pc(g42)}, seed 43 {pc(g43)})"
    what = f"new codes change the error on unseen crops (each crop's RMSE, averaged) by {said} against the same codes"
    text = {True: f"Trained on MM-5B's 10,116 training crops for 10 epochs, {what}: the networks are trained. This does not predict 3 points.",
            None: f"A near miss: {what}; the rule asks for {-100 * bar:+.0f}%. Seed 43 is fine-tuned and measured too, and the mean of the two seeds decides.",
            False: f"Stop: trained on MM-5B's 10,116 training crops for 10 epochs, {what}; the rule asked for {-100 * bar:+.0f}%. No network was trained. "
                   "A longer fine-tuning is untested, and this says nothing about a tokenizer trained on more images."}[on]
    return {"gains": gains, "gain": g, "go_on": on, "text": text}


def folder(arm, seed) -> Path:
    return TM / f"{arm}_s{seed}"


def make_folder(d: Path) -> Path:
    """A STEP6_PIX_OUT for point 3's code: the known records by link, and our own cache/T.npy."""
    c = d / "pix" / "cache"
    c.mkdir(parents=True, exist_ok=True)
    for a, b in ((d / "pix" / "run_P", PIX / "run_P"), (d / "pix" / "s43", PIX / "s43"), (c / "P.npy", PIX / "cache" / "P.npy")):
        if not a.is_symlink():
            a.symlink_to(b)
    return c


def cmd_known(a) -> int:
    D, T, e = Crops(), TF.Rows(PIX / "cache" / "T.npy"), {}
    for s, q in D.rows.items():
        e[s] = float(np.mean([rmse(T[i][None], D.x[i][None])[0] for i in q]))
    put(OUT / "known_error.json", {"when": now(), "code_sha256": CODE, "error": e})
    print(e, flush=True)
    return 0


def cmd_rebuild(a) -> int:
    if not all((RUNS / name(x, a.seed) / "done.json").exists() for x in ARMS):
        raise SystemExit("both fine-tunes of a seed end before its test crops are rebuilt")
    gpu, D = PX.card(a.expect_gpu), Crops()
    c = make_folder(folder(a.arm, a.seed))
    tok, sched, weights = tuned(a.arm, a.seed)
    tok.eval()
    part, st, codes_f = c / "T.part.npy", c / "T_done.json", c / "codes.npy"
    n = LIMIT or len(D.c)
    nb = -(-n // 32)
    key = {"weights": weights, "code": CODE, "gpu": gpu, "steps": STEPS}
    done = load(st) if st.exists() and part.exists() else {"batches": 0, **key}
    if {k: done[k] for k in key} != key:
        raise SystemExit("the partial images are another version's")
    mode = "r+" if done["batches"] else "w+"
    x = np.lib.format.open_memmap(part, mode=mode, dtype=np.float16, shape=(n, 10, 224, 224))
    cd = np.lib.format.open_memmap(codes_f, mode=mode, dtype=np.uint16, shape=(n, 14, 14))
    er = np.lib.format.open_memmap(c / "error.npy", mode=mode, dtype=np.float64, shape=(n, 2))       # against its own pixels, and the next crop's
    t0, b0 = time.time(), done["batches"]
    for b in range(b0, nb):
        r = np.arange(b * 32, min((b + 1) * 32, n))
        own = D.stack(r)
        cd[r] = encode(tok, own) if a.arm == "new" else D.code(r)
        y = rebuild(tok, sched, np.asarray(cd[r]), b)
        x[r] = y.astype(np.float16)
        er[r] = np.stack([rmse(y, own), rmse(y, np.roll(own.numpy(), 1, 0))], 1)       # here, not at the end: an idle card looks like a hang
        if DIE and b == DIE:
            os._exit(9)
        if b % 10 == 9 or b == nb - 1:
            x.flush(), cd.flush(), er.flush()
            done["batches"] = b + 1
            put(st, done)
            print(f"  {b + 1}/{nb} batches, {(time.time() - t0) / (b + 1 - b0) / 32:.3f} s a crop", flush=True)
    del x
    os.replace(part, c / "T.npy")
    e, nxt = np.asarray(er[:, 0]), float(er[:, 1].mean())
    r = {"when": now(), "arm": a.arm, "seed": a.seed, "weights_sha256": weights, "code_sha256": CODE, "error": {s: float(e[q[q < n]].mean()) for s, q in D.rows.items() if (q < n).any()},
         "another_crop": nxt, "codes_used": int(len(np.unique(cd))), "ok": bool(e.mean() < 0.7 * nxt)}
    put(c.parent.parent / "images.json", r)
    print(json.dumps(r), flush=True)
    return 0 if r["ok"] else 1


# --------------------------------------------------------------------------------------------------- the chain
def tm_env(d: Path) -> str:
    return f"STEP6_PIX_OUT={d}/pix TMFT_OUT={d}/tmft S2FT_TMCODE={TMCODE}"


def tm_done(arm, s) -> dict:
    f = folder(arm, s) / "tmft/runs" / TMRUN.format(s) / "done.json"
    d = load(f) if f.exists() else {}
    return d if d.get("diverged") or "last_file" in d else {}


FINER = "mm5b_finer_all_upernet_lr0.0001_fixed_s{}"                           # point 3's own name for the image from tokens at twice the resolution


def control() -> str:
    """Who runs the positive control: "point3" (its runs, its test maps) or "own", as the file CONTROL says; one of the two, never both."""
    f = OUT / "CONTROL"
    c = f.read_text().strip() if f.exists() else "point3"
    if c not in ("point3", "own"):
        raise SystemExit(f"CONTROL says {c!r}")
    if c == "own" and any((TMFT / "runs" / FINER.format(s)).exists() for s in SEEDS):
        raise SystemExit("STOP CONTROL says own, but point 3 has a folder for it already")
    return c


def finer_run(s) -> tuple:
    return (TMFT, FINER.format(s)) if control() == "point3" else (folder("finer", s) / "tmft", TMRUN.format(s))


def units():
    """(name, minutes, done?, where the command runs, command) in order; stops where the rule stops."""
    me = "eo/experiments/paper_c/s2_tokenizer_ft.py"
    for arm in ARMS:
        while True:
            r = pick_rate(arm, pilots(arm))
            if "rate" in r:
                break
            yield f"rate {r['run']:g}, {arm} codes", 12, False, "own", f"{me} train --arm {arm} --seed 42 --lr {r['run']:g} --pilot"
            return
    for s in SEEDS:
        for arm in ARMS:
            yield f"fine-tune, {arm} codes, seed {s}", 55, (RUNS / name(arm, s) / "done.json").exists(), "own", f"{me} train --arm {arm} --seed {s}"
            if (RUNS / name(arm, s) / "done.json").exists() and load(RUNS / name(arm, s) / "done.json")["diverged"]:
                raise SystemExit(f"STOP {arm} seed {s} diverged")
        if s == 42:
            near = (OUT / "early_s42.json").exists() and load(OUT / "early_s42.json")["go_on"] is None
            yield "error of the average of 4 rebuilds, seed 42", 20, near or (OUT / "early.json").exists(), "own", f"{me} measure --seed 42"
        elif near:
            yield "error of the average of 4 rebuilds, seed 43", 20, (OUT / "early.json").exists(), "own", f"{me} measure --seed 43"
        if (OUT / "early.json").exists() and not load(OUT / "early.json")["go_on"]:
            return
    if load(OUT / "early.json")["go_on"] is not True:                         # raises too if there is no decision: no network without a "go on"
        raise SystemExit("STOP the early stop has not said to go on")
    for s in SEEDS:
        for arm in ARMS:
            yield f"rebuild every crop, {arm} codes, seed {s}", 30, (folder(arm, s) / "images.json").exists(), "own", f"{me} rebuild --arm {arm} --seed {s}"
    me_tm = "eo/experiments/paper_c/s2_tokenizer_tm.py"
    mine = [("finer", s) for s in SEEDS] if control() == "own" else []
    for arm, s in mine + [(x, s) for s in SEEDS for x in ARMS]:
        d = folder(arm, s)
        if arm == "finer" and not (d / "pix/cache/T.npy").exists():
            (make_folder(d) / "T.npy").symlink_to(PIX / "cache" / "T2.npy")
        r = tm_done(arm, s)
        yield f"TerraMind reads {arm} codes, seed {s}", 47, bool(r), "own", f"{tm_env(d)} {me_tm} train {TMARGS.format(s)}"
        if r and (r["diverged"] or not (r["reread_ok"] and r["wrong_image_ok"] and r["top_ok"] and r["recorded_views_checked"])):
            raise SystemExit(f"STOP TerraMind on {arm} seed {s}: diverged, or its saved weights, its wrong-image check or its crops' order failed")
    yield "the known image's error", 5, (OUT / "known_error.json").exists(), "cpu", f"{me} known"
    for arm in ([] if not mine else ["finer"]) + list(ARMS):                  # only here is a test crop's map made
        for s in SEEDS:
            d = folder(arm, s)
            if tm_done(arm, s) and not (d / "tmft/GO_TEST").exists():
                (d / "tmft/GO_TEST").write_text(f"every network trained, {now()}\n")
            for save in SAVES if arm != "finer" else SAVES[:1]:
                yield (f"TerraMind's test maps, {arm} codes, seed {s}, save by {save}", 4, (d / "tmft/runs" / TMRUN.format(s) / f"maps_test_{save}/metadata.json").exists(), "own",
                       f"{tm_env(d)} {me_tm} predict --run {TMRUN.format(s)} --save {save} --split test")
    for s in SEEDS:
        t, run = finer_run(s)
        if not (t / "runs" / run / "maps_test_score/metadata.json").exists():
            raise SystemExit(f"STOP the positive control has no test maps yet: {run}. Everything else is done; start the chain again when they are there")
    yield "read", 5, (OUT / "read.json").exists(), "cpu", f"{me} read"


def cmd_next(a) -> int:
    for n, m, done, where, cmd in units():
        if not done:
            print(f"{where}|{n}|{m}|{cmd}")
            return 0
    e = load(OUT / "early.json")
    print("DONE|" + (e["text"] if not e["go_on"] else load(OUT / "read.json")["text"]))
    return 0


# ---------------------------------------------------------------------------------------------------- the read
def confusions(maps: dict, truth, scene, S: int) -> dict:
    """{level: (S, n, n)} of {level: maps}, on labelled pixels; rows the truth."""
    import consistency_step6_read as R
    par = {1: R.P1, 2: R.P2, 3: np.arange(19)}
    z = {k: np.zeros((S, R.NCLS[k], R.NCLS[k]), np.int64) for k in maps}
    for i in range(len(scene)):
        t = np.asarray(truth[i])
        L = t > 0
        for k, m in maps.items():
            n, q = R.NCLS[k], np.asarray(m[i])[L].astype(np.int64)
            if q.size and (q.min() < 1 or q.max() > n):
                raise ValueError(f"crop {i}: L{k} outside 1..{n}")
            z[k][scene[i]] += np.bincount((par[k][t[L]].astype(np.int64) - 1) * n + q - 1, minlength=n * n).reshape(n, n)
    return z


def passes(d: dict, bar: float) -> bool:
    return d["mean"] >= bar and d["ci"][0] > 0 and all(s["ci"][0] > 0 for s in d["seeds"])


def failed(d: dict, bar: float) -> str:
    """The conditions of passes() that d fails, in words; "" if none."""
    if d["mean"] < bar:                                                       # enough on its own; the intervals stand beside it
        return f"the mean is below {bar:g}"
    w = ["the interval of the mean reaches 0"] if d["ci"][0] <= 0 else []
    return " and ".join(w + [f"seed {n}'s own interval reaches 0" for n, s in zip(SEEDS, d["seeds"]) if s["ci"][0] <= 0])


def verdict(by_save: dict, share: dict, controls: bool, finer: float, bar: float = BAR) -> dict:
    """by_save: {save: {"mean", "ci", "seeds": [{"delta", "ci"}] * 2, "gaps": {arm: seed gap}}}, decided at the saves DECIDE; share:
    {arm: 1 - error on training / on selection crops}; finer: what this network gains from the finer tokens' image. The plan's 1.6."""
    if not controls:
        return {"verdict": "invalid", "text": "Invalid: another crop's image did not score below half."}
    top = by_save["score"]
    ok = [passes(by_save[s], bar) for s in DECIDE]
    one = lambda d: (f"{d['mean']:+.2f} points [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] (" + ", ".join(f"seed {n} {x['delta']:+.2f}" for n, x in zip(SEEDS, d["seeds"])) + ")"
                     + (", about a seed gap" if abs(d["mean"]) <= max(d["gaps"].values()) else "") + (f"; not enough, because {failed(d, bar)}" if failed(d, bar) else ""))
    say = f"New codes against the same codes at the finest level: at the best-scoring save {one(top)}. At the last epoch {one(by_save['last'])}."
    if all(ok):
        return {"verdict": "go on", "text": f"Worth a next step, not a finding. {say}"}
    if any(ok):
        return {"verdict": "depends on the save", "text": f"Not settled: it depends on which save is read. {say}"}
    if share["new"] > share["same"] + VOID or share["new"] > share["released"] + VOID_RELEASED:
        return {"verdict": "void", "text": f"Not settled: the tokenizer memorised its training crops. {say}"}
    if finer < bar:
        return {"verdict": "blunt", "text": f"Not settled: this network gains only {finer:+.2f} points even from tokens at twice the resolution, so it can hardly tell. {say}"}
    if all(by_save[s]["ci"][1] < bar for s in DECIDE):
        return {"verdict": "stop", "text": f"Stop: after 10 epochs, new codes from this small set gain less than {bar:g} points. {say} A longer fine-tuning is untested."}
    return {"verdict": "stop, not shown", "text": f"Stop: after 10 epochs, a gain of {bar:g} points was not shown. {say} A longer fine-tuning is untested."}


def cmd_read(a) -> int:
    import consistency_step6_read as R
    v = R.test_views()
    scene, names = R.scene_index(v, np.arange(len(v)))
    truth, W = np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r"), R.boot_weights(len(names))
    vh = hashlib.sha256(v.view.to_numpy(np.int64).tobytes()).hexdigest()

    def one(tmft: Path, run: str, save: str) -> dict:
        d = tmft / "runs" / run / f"maps_test_{save}"
        m = load(d / "metadata.json")
        if m["views_sha256"] != vh or m["n"] != len(v) or any(sha(d / f"{q}_L3.npy") != m["maps_sha256"][f"{q}_L3"] for q in ("argmax", "wrong")):
            raise SystemExit(f"{d}: not this read's maps")
        lv = load(d.parent / "done.json")["cfg"]["levels"]
        z = confusions({k: np.load(d / f"argmax_L{k}.npy", mmap_mode="r") for k in lv}, truth, scene, len(names))
        w = confusions({3: np.load(d / "wrong_L3.npy", mmap_mode="r")}, truth, scene, len(names))
        return {k: R.miou_stat(q, W) for k, q in z.items()} | {"wrong": float(R.miou_stat(w[3], W)[0])}

    res, by_save, wrong_ok, table = {}, {}, True, {}
    known = {s: one(TMFT, TMRUN.format(s), "score") for s in SEEDS}
    fine = {s: one(*finer_run(s), "score") for s in SEEDS}
    for s in SEEDS:                                                           # the control must be the known setting on the finer image
        t, run = finer_run(s)
        q, k = (load(x / "runs" / y / "done.json") for x, y in ((t, run), (TMFT, TMRUN.format(s))))
        if q["init_sha256"] != k["init_sha256"] or q["views"] != k["views"] or any(q["cfg"][z] != k["cfg"][z] for z in ("way", "decoder", "lr", "schedule", "levels", "seed")):
            raise SystemExit(f"{run}: not the known rebuilt arm's setting")
    dl = [(100 * (fine[s][3][0] - known[s][3][0]), 100 * (fine[s][3][1] - known[s][3][1])) for s in SEEDS]
    finer = {"mean": float(np.mean([p for p, _ in dl])), "ci": R.interval(np.mean([r for _, r in dl], 0)), "seeds": [float(p) for p, _ in dl]}
    wrong_ok &= all(x["wrong"] < 0.5 * x[3][0] for x in fine.values())
    for save in SAVES:
        X = {(arm, s): one(folder(arm, s) / "tmft", TMRUN.format(s), save) for arm in ARMS for s in SEEDS}
        if save in DECIDE:
            wrong_ok &= all(x["wrong"] < 0.5 * x[3][0] for x in X.values())
        for k in (1, 2, 3):
            dl = [(100 * (X["new", s][k][0] - X["same", s][k][0]), 100 * (X["new", s][k][1] - X["same", s][k][1])) for s in SEEDS]
            d = {"mean": float(np.mean([p for p, _ in dl])), "ci": R.interval(np.mean([r for _, r in dl], 0)),
                 "seeds": [{"delta": float(p), "ci": R.interval(r)} for p, r in dl],
                 "gaps": {arm: 100 * abs(float(X[arm, 42][k][0] - X[arm, 43][k][0])) for arm in ARMS}}
            res.setdefault(save, {})[f"L{k}"] = d
        by_save[save] = res[save]["L3"]
        table[save] = {f"{arm} codes, seed {s}": {f"L{k}": 100 * float(x[k][0]) for k in (1, 2, 3)} | {"another crop's image": 100 * x["wrong"]} for (arm, s), x in X.items()}
        if save in DECIDE:
            for s, x in fine.items() if save == "score" else ():
                table[save][f"finer tokens' image, seed {s}"] = {f"L{k}": 100 * float(x[k][0]) for k in (1, 2, 3)}
        for d in sorted((TMFT / "runs").glob("mm5b_*_all_upernet_lr0.0001_fixed_s4[23]")):      # point 3's arms, where their test maps exist
            if d.name.split("_")[2] == "all" and "_finer_" not in d.name and (d / f"maps_test_{save}" / "metadata.json").exists():
                x = one(TMFT, d.name, save)
                table[save][f"point 3: {d.name.split('_')[1]}, seed {d.name[-2:]}"] = {f"L{k}": 100 * float(x[k][0]) for k in (1, 2, 3)}
    err = {f"{arm}_s{s}": load(folder(arm, s) / "images.json")["error"] for arm in ARMS for s in SEEDS}
    share = {arm: float(np.mean([1 - err[f"{arm}_s{s}"]["train"] / err[f"{arm}_s{s}"]["val"] for s in SEEDS])) for arm in ARMS}
    err["released"] = load(OUT / "known_error.json")["error"]
    share["released"] = 1 - err["released"]["train"] / err["released"]["val"]
    r = {"when": now(), "code_sha256": CODE, **verdict(by_save, share, wrong_ok, finer["mean"]), "differences": res, "finer tokens' gain (positive control)": finer, "table": table, "rebuild_error": err,
         "memorised_share": share, "codes_used": {f"{arm}_s{s}": load(folder(arm, s) / "images.json")["codes_used"] for arm in ARMS for s in SEEDS}}
    put(OUT / "read.json", r)
    print(json.dumps(r, indent=1), flush=True)
    return 0


# --------------------------------------------------------------------------------------------------- the checks
def tiny(tag: str, *args, resume: bool = False, on: str = "gpu", exact: bool = False, forget: bool = False) -> dict:
    d = OUT / "check_tmp" / tag                                               # this check's own scratch folder
    if d.exists():
        shutil.rmtree(d)
    env = {**os.environ, "S2FT_OUT": str(d), "OMP_NUM_THREADS": "4"} | ({"CUDA_VISIBLE_DEVICES": ""} if on == "cpu" else {})
    env |= {"S2FT_EXACT": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"} if exact else {}
    env |= {"S2FT_FORGET": "1"} if forget else {}
    go = lambda *x: subprocess.run([sys.executable, "-X", "faulthandler", __file__, "train", *args, "--tiny", on, *x], env=env, capture_output=True, text=True)
    if resume:
        z = go("--die-after", "1")
        if z.returncode != 9:
            raise SystemExit(z.stderr[-3000:])
    z = go()
    if z.returncode or (resume and "resumed after epoch 1" not in z.stdout):
        raise SystemExit(f"{tag}: rc {z.returncode}\n{z.stdout[-1500:]}\n{z.stderr[-3000:]}")
    r = load(next((d / "runs").glob("*/done.json")))
    shutil.rmtree(d)
    return r


def c1(on) -> dict:
    c = Crops().c
    tr = c.row[c.split == "train"].to_numpy()
    caught = False
    only_training(tr, c)
    try:
        only_training(np.append(tr, c.row[c.split == "val"].iloc[0]), c)
    except SystemExit:
        caught = True
    return {"ok": len(tr) == 10116 and caught, "crops": len(tr), "ctrl_planted_caught": caught}


def c2(on) -> dict:
    D, g = Crops(), np.random.default_rng(2)
    rows, ks = g.choice(D.rows["train"], 64, replace=False), g.integers(0, 8, 64)
    got, want = encode(tokenizer("cuda")[0], D.stack(rows, ks)), D.code(rows, ks)
    eq, ct = float((got == want).mean()), float((got == np.roll(want, 1, 0)).mean())
    return {"ok": eq >= 0.999 and ct < 0.5, "equal": eq, "ctrl_next_crop": ct}


def c3(on) -> dict:
    import torch
    D = Crops()
    rows = np.array(load(PIX / "steps.json")["rows"])
    tok, _ = tokenizer("cuda")
    x10, codes = D.stack(rows), D.code(rows)
    ten = PX.ten_index()

    def one(cd):
        s = []
        gen = torch.Generator("cuda").manual_seed(0)
        for i in (0, 32):
            x = TF.fill12(x10[i:i + 32].cuda())
            t = torch.full((32,), tok.num_train_timesteps - 1, device="cuda")
            z = tok.noise_scheduler.add_noise(x, torch.randn(x.shape, device="cuda", generator=gen), t)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                o = tok.decoder(z, t, tok.tokens_to_embedding(torch.from_numpy(cd[i:i + 32]).cuda()), cond_mask=None, orig_res=None)
            s.append(float(((o.float() - x)[:, ten] ** 2).mean()))
        return math.sqrt(np.mean(s))
    a, b = one(codes), one(np.roll(codes, 1, 0))
    return {"ok": abs(a - 0.1623) < 0.002 and b > 2 * a, "one_step_error": a, "ctrl_another_crops_codes": b}


def c4(on) -> dict:
    kw = ("--lr", "1e-4", "--crops", "16" if on == "gpu" else "4", "--bs", "8" if on == "gpu" else "2", "--epochs", "1", "--seed", "42")
    r = {arm: tiny(f"c4_{arm}", "--arm", arm, *kw, on=on)["moved"] for arm in ARMS}
    want = {"new": {"encoder": True, "decoder": True}, "same": {"encoder": False, "decoder": True}}
    return {"ok": r == want and r["new"] != want["same"] and r["same"] != want["new"], "moved": r}


def c5(on) -> dict:
    D = Crops()
    tok, sched = tokenizer("cuda")
    T = TF.Rows(PIX / "cache" / "T.npy")
    eq, ct = [], []
    for b in (0, 200, len(D.c) // 32):
        r = np.arange(b * 32, min((b + 1) * 32, len(D.c)))
        want = np.stack([T[i] for i in r])
        eq.append(np.array_equal(rebuild(tok, sched, D.code(r), b).astype(np.float16), want))
        ct.append(np.array_equal(rebuild(tok, sched, D.code(r), b + 1).astype(np.float16), want))
    return {"ok": all(eq) and not any(ct), "bit_equal": eq, "ctrl_other_noise": ct}


def c6(on) -> dict:
    """Exact: with kernels that repeat themselves, a stopped and resumed run ends on the whole run's very weights. (The first two versions compared losses of
    ordinary runs, which a card does not repeat, against a bar of 1e-3: 0.00058 passed, 0.00101 did not.) Then the same at the real batch: it must fit."""
    kw = lambda n, bs: ("--arm", "new", "--lr", "1e-4", "--crops", str(n), "--bs", str(bs), "--epochs", "2", "--seed")
    small = kw(8, 4) if on == "gpu" else kw(4, 2)
    o = {k: tiny(f"c6_{k}", *small, "43" if k == "other seed" else "42", resume=k in ("resumed", "forgets the optimizer"), forget=k == "forgets the optimizer", on=on, exact=True)
         for k in ("whole", "repeat", "resumed", "forgets the optimizer", "other seed")}
    same = {k: v["last"] == o["whole"]["last"] for k, v in o.items() if k != "whole"}
    r = {"ok": same == {"repeat": True, "resumed": True, "forgets the optimizer": False, "other seed": False}, "last weights equal the whole run's": same}
    if on == "gpu":
        big = {k: tiny(f"c6_{k}", *kw(2 * BATCH, BATCH), "42", resume=k == "resumed") for k in ("whole", "repeat", "resumed")}
        gap = lambda k: {e: abs(big["whole"]["train_loss"][e] / big[k]["train_loss"][e] - 1) for e in ("1", "2")}
        r |= {"real batch, ordinary kernels, loss difference by epoch (no bar)": {k: gap(k) for k in ("repeat", "resumed")}, "card_memory_GB": {k: v["card_memory_GB"] for k, v in big.items()}}
    return r


def c7(on) -> dict:
    """640 steps on 32 crops. The first version took 160 steps and fell 4.98%, under the same bar of 5%: it was made longer, the bar stayed."""
    kw = ("--arm", "new", "--crops", "32", "--bs", "8", "--epochs", "10", "--on-itself", "--seed", "42", "--lr")
    a, b = tiny("c7", *kw, "1e-4", on=on), tiny("c7_ctrl", *kw[:7], "2", *kw[8:], "0", on=on)
    f = lambda r: 1 - r["best"]["error"] / r["error"]["0"]
    return {"ok": f(a) >= 0.05 and abs(f(b)) < 0.005, "error_falls_by": f(a), "ctrl_rate_0": f(b), "error_by_epoch": a["error"], "train_loss_by_epoch": a["train_loss"], "seconds": a["seconds"]}


def c11(on) -> dict:
    t = OUT / "check_tmp" / "c11"
    if t.exists():
        shutil.rmtree(t)

    def go(*x, rc=0, says="", **e):
        z = subprocess.run([sys.executable, "-X", "faulthandler", __file__, *x], env={**os.environ, "S2FT_OUT": str(t), "OMP_NUM_THREADS": "4", **e}, capture_output=True, text=True)
        if z.returncode != rc or says not in z.stderr:
            raise SystemExit(f"{x}: rc {z.returncode}\n{z.stdout[-1500:]}\n{z.stderr[-3000:]}")
    for arm, seed in ((x, y) for y in ("42", "43") for x in ARMS):
        go("train", "--arm", arm, "--seed", seed, "--lr", "1e-4", "--tiny", "gpu", "--crops", "16", "--bs", "8", "--epochs", "1")
    h = {}
    for k, arm, die in (("whole", "new", 0), ("resumed", "new", 15), ("ctrl", "same", 0)):
        x = ("rebuild", "--arm", arm, "--seed", "42")
        if die:
            go(*x, rc=9, S2FT_LIMIT="640", S2FT_DIE_AFTER_BATCH=str(die))
            if load(t / "tm" / "new_s42" / "pix/cache/T_done.json")["batches"] != 10:
                raise SystemExit("the stopped rebuild did not stop where it was told to")
        go(*x, S2FT_LIMIT="640")
        c = t / "tm" / f"{arm}_s42" / "pix/cache"
        h[k] = [sha(c / f"{q}.npy") for q in ("T", "codes", "error")]
        shutil.rmtree(t / "tm")                                               # our own images; the links in it are not followed
    go("measure", "--seed", "42", S2FT_LIMIT="64")
    e = load(t / "early_s42.json")
    put(t / "early_s42.json", e | {"go_on": False})
    go("measure", "--seed", "43", rc=1, says="only after a near miss", S2FT_LIMIT="64")                      # control: without a near miss there is no second reading
    put(t / "early_s42.json", e | {"go_on": None})
    (t / "early.json").unlink(missing_ok=True)                                # seed 42's own decision, if it made one
    go("measure", "--seed", "43", S2FT_LIMIT="64")
    e2 = load(t / "early.json")
    two = (e2["go_on"] is not None and e2["gains"][0] == e["gain"] and abs(e2["gain"] - sum(e2["gains"]) / 2) < 1e-12 and e2["gains"][1] != e["gain"]
           and e2["error"]["released"] == e["error"]["released"] and e2["error"]["new"] != e["error"]["new"] and e2["error"]["same"] != e["error"]["same"])
    shutil.rmtree(t)
    return {"ok": h["whole"] == h["resumed"] and h["whole"][0] != h["ctrl"][0] and all(0 < v < 1 for v in e["error"].values()) and two, "same_after_a_stop": h["whole"] == h["resumed"],
            "ctrl_other_arm": h["whole"][0] == h["ctrl"][0], "early_measure_ran": sorted(e), "second_seed_ran_and_the_mean_decides": two,
            "ctrl_no_second_seed_without_a_near_miss": "refused"}


def c8(on) -> dict:
    """Tiny CPU runs of point 3's code: from its own folder; through our wrapper from ours, with the known image; and with another."""
    look = ("import hashlib, sys; sys.path.insert(0, 'eo/experiments/paper_c'); import numpy as np, terramind_ft as TF; D = TF.Data('rebuilt'); h = hashlib.sha256()\n"
            "for w in np.random.default_rng(0).choice(D.v.view[D.v.split != 'test'].to_numpy(), 64, replace=False): h.update(D.image(int(w)).tobytes())\nprint(h.hexdigest())")

    def run(prog, pix, out):
        env = {**os.environ, "STEP6_PIX_OUT": str(pix), "TMFT_OUT": str(out), "S2FT_TMCODE": str(TMCODE), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1"}
        for cmd in (["-c", look], [str(prog), "train", *TMARGS.format(42).split(), "--smoke", "cpu"]):
            z = subprocess.run([sys.executable, *cmd], cwd=TMCODE, env=env, capture_output=True, text=True)
            if z.returncode:
                raise SystemExit(z.stderr[-3000:])
            if cmd[0] == "-c":
                images = z.stdout.split()[-1]
        f = next((out / "runs").glob("*/done.json"))
        d = load(f)
        last = None
        if "last_file" in d:
            import torch
            h = hashlib.sha256()                                              # PX.net_hash, on the stored file
            for k, v in sorted(torch.load(f.parent / d["last_file"], weights_only=True).items()):
                h.update(k.encode()), h.update(v.numpy().tobytes())
            last = h.hexdigest()
        if not d["recorded_views_checked"]:
            raise SystemExit("the crops' recorded order was not checked: a records link is missing")
        return {"images": images, "init": d["init_sha256"], "views": d["views"], "first": d["train_loss"]["1"], "end": d["last_weights_sha256"], "stored_last": last}
    t = OUT / "check_tmp" / "c8"
    if t.exists():
        shutil.rmtree(t)                                                      # our own links and tiny runs; links are not followed
    for x, img in (("known", "T.npy"), ("other", "P.npy")):
        (make_folder(t / x) / "T.npy").symlink_to(PIX / "cache" / img)
    ours = Path(__file__).with_name("s2_tokenizer_tm.py")
    h = {"theirs": run("eo/experiments/paper_c/terramind_ft.py", PIX, t / "theirs"), "ours": run(ours, t / "known/pix", t / "known/tmft"), "ctrl": run(ours, t / "other/pix", t / "other/tmft")}
    shutil.rmtree(t)
    same = lambda p, q: [h[p][k] == h[q][k] for k in ("images", "init", "views")] + [abs(h[p]["first"] / h[q]["first"] - 1) < 1e-3]
    stored = h["ours"]["stored_last"] == h["ours"]["end"] != h["ours"]["init"]
    return {"ok": all(same("theirs", "ours")) and same("theirs", "ctrl") == [False, True, True, False] and stored, "images, start, crops, first loss equal": same("theirs", "ours"),
            "ctrl_another_image": same("theirs", "ctrl"), "stored_last_epoch_is_the_last": stored, "first_loss": {k: v["first"] for k, v in h.items()}}


def c9(on) -> dict:
    import consistency_step6_read as R
    v = R.test_views()
    scene, names = R.scene_index(v, np.arange(len(v)))
    truth, m = np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r"), np.load(PIX / "run_P" / "maps" / "full_L3.npy")
    want = load(PIX / "read_PT.json")["miou"]["P"]
    f = lambda q: {f"L{k}": 100 * float(R.miou(z.sum(0))) for k, z in confusions({1: R.P1[q], 2: R.P2[q], 3: q}, truth, scene, len(names)).items()}
    got, ctl = f(m), f(np.roll(m, 1, 0))
    return {"ok": all(abs(got[k] - want[k]) < 1e-9 for k in want) and abs(ctl["L3"] - want["L3"]) > 1, "miou": got, "ctrl_one_crop_over": ctl["L3"]}


def c10(on) -> dict:
    d = lambda m, lo, hi, s=(1., 1.), gap=.5: {"mean": m, "ci": [lo, hi], "seeds": [{"delta": m, "ci": [x, hi]} for x in s], "gaps": {"new": gap, "same": gap}}
    sh = lambda n, m=.04, r=.02: {"new": n, "same": m, "released": r}
    fine, good, low, wide = sh(.05), d(5, 2, 8), d(1, -1, 2.5, (-1, -1)), d(2, -1, 6, (-1, -1))
    V = lambda s, l, q=fine, c=True, f=6.0, **k: verdict({"score": s, "last": l, "loss": low}, q, c, f, **k)
    got = {"go on": V(good, good), "depends on the save": V(good, low), "depends on the save ": V(low, good), "void": V(low, low, sh(.20)), "void ": V(low, low, sh(.20, .18)),
           "void  ": V(low, low, sh(.0901, .04, .08)), "stop": V(low, low), "stop ": V(low, low, sh(.0899, .04, .08)), "blunt": V(low, low, f=2.9), "stop  ": V(low, low, f=3.0),
           "stop, not shown": V(wide, wide), "invalid": V(good, good, c=False), "stop, not shown ": V(d(4, 1, 7, (2, -1)), d(4, 1, 7, (2, -1))),
           "stop, not shown  ": V(low, d(3.5, -1, 7)), "stop, not shown   ": V(d(3.5, -1, 7), low), "stop, not shown    ": V(low, d(1, -1, 3.0, (-1, -1))),
           "go on ": V(good, good, sh(.5), f=0), "go on  ": V(d(3.0, 2, 8, gap=4), d(3.0, 2, 8))}
    ok = {k: v["verdict"] == k.strip() for k, v in got.items()}
    ok["a seed gap is said"] = "about a seed gap" in got["go on  "]["text"] and "seed gap" not in got["go on"]["text"]
    t = got["stop, not shown "]["text"]                                       # the mean is over 3, one seed fails: the text must say so
    ok["the failed condition is named"] = t.count("not enough, because seed 43's own interval reaches 0;") + t.count("not enough, because seed 43's own interval reaches 0.") == 2
    ok["no failed condition in a pass"] = "not enough" not in got["go on"]["text"] and got["depends on the save"]["text"].count("not enough") == 1
    ok["both saves and seeds in every text"] = all(all(q in v["text"] for q in ("best-scoring save", "last epoch")) and v["text"].count("seed 42 ") == 2 for k, v in got.items() if k != "invalid")
    ok["the length is said"] = all(("A longer fine-tuning is untested" in v["text"]) == v["verdict"].startswith("stop") for v in got.values()) and "longer fine-tuning is untested" in early(.03)["text"]
    ok["just under the bar"] = V(d(2.9999, 2, 8), d(2.9999, 2, 8))["verdict"] == "stop, not shown"
    E = lambda *x: early(*x)["go_on"]
    ok["early, one seed"] = E(.10) is True and E(1 - .9 * .2 / .2) is True and E(.0999) is None and E(.05) is None and E(.0499) is False and E(-.1) is False and "+10.0%" in early(-.1)["text"]
    ok["early, two seeds"] = E(.08, .12) is True and E(.08, .1199) is False and E(.09, .06) is False and E(.05, .30) is True
    ok["early, both seeds in the text"] = all(q in early(.08, .06)["text"] for q in ("-7.0% on average", "seed 42 -8.0%", "seed 43 -6.0%")) and "Stop" not in early(.08)["text"]
    ok["early, the text never reads as the bar it misses"] = all(q in early(*x)["text"] for x, q in (((.08, .1199), "-9.995% on average"), ((.0999999,), "-9.99999%"), ((.0499,), "-4.99%"), ((.10,), "-10.0%")))
    ft43, m42, m43, go = "fine-tune, new codes, seed 43", "error of the average of 4 rebuilds, seed 42", "error of the average of 4 rebuilds, seed 43", "rebuild every crop, new codes, seed 42"
    ok["the queue"] = {k: planned(*x) == w for k, x, w in (
        ("not measured", (), m42), ("stop", ("stop", "stop"), ""), ("go on", ("go", "go"), ft43), ("go on, tuned", ("go", "go", True), go), ("near miss", ("near",), ft43), ("near miss, tuned", ("near", None, True), m43),
        ("near miss, then stop", ("near", "stop", True), ""), ("near miss, then go on", ("near", "go", True), go), ("a stop cut between its two saves", (None, "stop"), ""),
        ("a stop whose decision is missing", ("stop",), m42), ("the same, tuned", ("stop", None, True), m42), ("a go whose decision is missing, tuned", ("go", None, True), m42))}
    bad = [k for k, v in ok["the queue"].items() if not v]
    ok["the queue"] = not bad or bad
    p = lambda e: pick_rate("x", e)
    mid = {1e-5: 3, 3e-5: 1, 1e-4: 2}
    ok["rate"] = p({}) == {"run": 1e-5} and p(mid)["rate"] == 3e-5 and p({1e-5: 1, 3e-5: 2, 1e-4: 3}) == {"run": 3.33e-6} and p({1e-5: 3, 3e-5: 2, 1e-4: 1}) == {"run": 3e-4} \
        and p({1e-5: 3, 3e-5: 2, 1e-4: 1, 3e-4: .5})["rate"] == 3e-4 and p({1e-5: 3, 3e-5: 2, 1e-4: 1, 3e-4: math.inf})["rate"] == 1e-4
    ctl = V(good, good, bar=6.0)["verdict"] != "go on" and early(.10, bar=.2)["go_on"] is not True and early(.08, near=.09)["go_on"] is False
    return {"ok": all(v is True for v in ok.values()) and ctl, "branches": ok, "ctrl_wrong_bar_changes_it": ctl, "texts": {k: v["text"] for k, v in got.items()} | {"early stop": early(.03)["text"], "early pass": early(.2)["text"], "near miss": early(.08)["text"], "near miss, then stop": early(.08, .06)["text"], "near miss, then pass": early(.08, .13)["text"]}}


CHECKS = {"C1": c1, "C2": c2, "C3": c3, "C4": c4, "C5": c5, "C6": c6, "C7": c7, "C8": c8, "C9": c9, "C10": c10, "C11": c11}
CARD = ("C2", "C3", "C4", "C5", "C6", "C7", "C11")


def cmd_check(a) -> int:
    f = OUT / ("check_cpu.json" if a.on == "cpu" else "check.json")
    res = load(f) if f.exists() else {}
    if res.get("code_sha256") != CODE:
        res = {}
    for k in (a.only.split(",") if a.only else CHECKS):
        if k in CARD and a.on == "gpu":
            PX.card(a.expect_gpu)
        t = time.time()
        res[k] = CHECKS[k](a.on)
        print(k, "PASS" if res[k]["ok"] else "FAIL", json.dumps(res[k], default=str), f"{time.time() - t:.0f} s", flush=True)
        res |= {"when": now(), "code_sha256": CODE, "batch": BATCH, "ok": all(res.get(q, {}).get("ok") for q in CHECKS)}
        put(f, res)
    print("checks", "PASS" if res["ok"] else "not all passed: " + ", ".join(q for q in CHECKS if not res.get(q, {}).get("ok")))
    return 0 if all(res[q]["ok"] for q in CHECKS if q in res) else 1


def cmd_time(a) -> int:
    """Real steps of both arms at a learning rate of 0: seconds and memory, with the optimizer, the average and a rebuild; no weight changes."""
    gpu = PX.card(a.expect_gpu)
    r = load(OUT / "time.json") if (OUT / "time.json").exists() else {}
    for arm in ARMS:
        d = tiny(f"time_{arm}", "--arm", arm, "--lr", "0", "--crops", str(40 * a.bs), "--bs", str(a.bs), "--epochs", "1", "--seed", "42")
        r[f"{arm}, batch {a.bs}"] = {"gpu": gpu, "when": now(), "seconds_for_40_steps_and_one_rebuild_of_32": d["seconds"], "card_memory_GB": d["card_memory_GB"]}
        put(OUT / "time.json", r)
        print(arm, r[f"{arm}, batch {a.bs}"], flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("measure", "next", "read", "known", "train", "rebuild", "check", "time"):
        p = sub.add_parser(c)
        p.add_argument("--expect-gpu", default=os.environ.get("S2FT_GPU", "TITAN V"))
        if c in ("train", "rebuild"):
            p.add_argument("--arm", choices=ARMS, required=True)
        if c in ("train", "rebuild", "measure"):
            p.add_argument("--seed", type=int, required=True)
        if c == "train":
            p.add_argument("--lr", type=float)
            p.add_argument("--pilot", action="store_true")
            p.add_argument("--tiny", choices=("cpu", "gpu"), help="a check's run: --crops, --bs and --epochs count")
            p.add_argument("--crops", type=int, default=16)
            p.add_argument("--epochs", type=int, default=1)
            p.add_argument("--on-itself", action="store_true", help="C7: the error is read on the crops trained on")
            p.add_argument("--die-after", type=int, default=0)
        if c in ("train", "time"):
            p.add_argument("--bs", type=int, default=BATCH)
        if c == "check":
            p.add_argument("--only")
            p.add_argument("--on", choices=("cpu", "gpu"), default="gpu")
    a = ap.parse_args()
    if a.cmd == "train" and a.lr is None and (a.pilot or a.tiny):
        ap.error("a pilot or a tiny run names its rate")
    return globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    raise SystemExit(main())
