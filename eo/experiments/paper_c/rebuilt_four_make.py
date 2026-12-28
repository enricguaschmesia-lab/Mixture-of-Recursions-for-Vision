#!/usr/bin/env python
"""Paper C, C16.TI: the pictures of CloudSen12's cuts and PASTIS's series rebuilt from our normal and our finer tokens, for rebuilt_four_train.py. `mor` env (mor-tok on lts4).

The rule is in docs/plans/paper_c_c16_scaling.md, "C16.TI". A picture is one unturned cut (224 px) or one unturned series (7 dates, 128 px), encoded as C16.TOF encodes (finer_four_encode.py's own
functions), decoded with 10 steps and the clamp off, and brought back to its own grid by averaging (finer_four_rebuild.py's own). Stored: standardized units, twelve bands, 16-bit floats.
    encode --task T --split S [--few] --expect-gpu CARD|none       IMG/T_S/{places,normal,finer}.npy; first: the normal tokens equal TO's stored ones (control: another picture's)
    gate                                                           P3 and P8
    try    --task T --expect-gpu CARD|none [--fake]                before the whole set, on the card: a few pictures of every arm, then one forward and backward of the training on them; keeps IMG/try_T.json only
    speed  --expect-gpu CARD                                       the decoder on 256 pictures at full precision and with TF32; writes IMG/speed.json, which `decode` obeys
    decode --task T --split S --arm TI1|TIF|TI4 --expect-gpu ...   IMG/T_S/ARM.npy, resumable; then the squared error of every 50th picture (control: another picture's)
Every decode has its own noise: seeded by arm, task, split and batch, on a fixed layout of batches. TI4 is the mean of TI1's decode and three more.
Test files cannot be opened (terramind_four's guard).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "tokenizer_contract")]
import numpy as np                                                            # noqa: E402
import finer_four_encode as E                                                 # noqa: E402
import finer_four_rebuild as B                                                # noqa: E402

K, F = E.K, E.F
IMG = Path(os.environ.get("TI_IMG", "/data/enric/data/tmft4/rebuilt"))
TASKS, SPLITS, ARMS = E.TASKS, ("train", "val"), ("TI1", "TIF", "TI4")
FRAMES, SIDE, STEPS, BATCH = E.FRAMES, E.SIDE, 10, 32
NOISES = {"TI1": 1, "TIF": 1, "TI4": 3}
PART = 512                                                                    # pictures a file
LIMIT = 0.01                                                                  # TF32's squared difference against that of two noises
ME = F.sha(__file__)
STAMP = f"{ME[:12]}+{E.ME[:12]}+{F.sha(B.__file__)[:12]}"
SAME_TOKENS = (STAMP, "0ca961df669e+c675c1ad1cd9+fe7dfb1be73c")               # the first version (fork ab56fd2) made its tokens as this one does; it failed at its first picture on a card


def places(t: str, split: str, few: bool = False) -> np.ndarray:
    """(n, 3): row, y0, x0 of every picture that a plan of seeds 42 to 44 or the validation reads, in order."""
    if split == "train":
        c = [F.COLS.index(k) for k in ("row", "y0", "x0")]
        e = np.concatenate([F.Examples(s).p[t] if not few else np.concatenate([F.Examples(s).at(t, u)[:2] for u in range(4)]) for s in F.SEEDS])
        return np.unique(e[:, c], axis=0)
    from eo.maps import tiling
    cut = [(y, x) for y, x, _ in tiling.plan("cloudsen12", 512)] if t == "cloudsen12" else [(0, 0)]
    rows = np.load(F.PACK / f"{t}_val_rows.npy")
    rows = rows if not few else np.concatenate([rows[:2], np.roll(rows, max(1, len(rows) // 2))[:2]])      # and those shown in their place by the trainer's own control
    return np.unique(np.array([(int(r), y, x) for r in rows for y, x in cut]), axis=0)


def strict(tf32: bool = False) -> None:
    import torch
    torch.set_float32_matmul_precision("high" if tf32 else "highest")         # importing terratorch lowers it
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32


class Blocks:
    """The CPU checks' stand-in for the decoder: a token paints its 16 x 16 pixels in twelve shades of its own, with a little noise. Its pictures are marked and never trained on but by the smoke runs."""

    @staticmethod
    def shade(codes):
        import torch
        c = codes.double()[..., None, :, :] * torch.tensor([1, 7, 31, 101, 211, 307, 401, 503, 601, 701, 809, 907], dtype=torch.float64).view(12, 1, 1)
        return (c % 15360 / 7680 - 1).float()

    def decode_tokens(self, codes, timesteps, scheduler):
        import torch
        x = self.shade(codes).repeat_interleave(16, -2).repeat_interleave(16, -1)
        return x + 0.05 * torch.randn(x.shape)


def tokenizer(dev: str, fake: bool = False):
    if fake:
        return Blocks(), None
    from terramesh_tok import tokenizers as T
    import clamp_test as CT
    tok = T.build("S2L2A", dev)
    return tok, CT.scheduler_like(tok, **CT.VARIANTS["noclip"])


def codes_of(tok, x) -> np.ndarray:
    """Pictures on their own grid, before standardization -> their 196 tokens each, 32 at a time (the contract's batch)."""
    import torch
    from eo.geobench import s2 as G
    sys.path.insert(0, str(F.REPO / "eo" / "scripts"))
    from tokenize_geobench import BATCH as N, encode_fixed
    assert N == 32 and torch.get_float32_matmul_precision() == "highest"
    with torch.no_grad():
        z = encode_fixed(tok, G.standardize(G.resample(x)))
    if z.shape != (len(x), 196) or z.min() < 0 or z.max() >= 15360:
        raise SystemExit("codes outside the tokenizer's range")
    return z.astype(np.uint16)


def seed_of(arm: str, t: str, split: str, i: int) -> int:
    """One number for every batch of decodes: no two of them share their noise."""
    if not 0 <= i < 10 ** 6:
        raise ValueError(i)
    return 10 ** 6 * (1 + ARMS.index(arm) + 3 * TASKS.index(t) + 6 * SPLITS.index(split)) + i


def paint(tok, sched, codes: np.ndarray, seed: int, dev: str):
    """(n, 196) tokens, n at most BATCH -> (n, 12, 224, 224) standardized; the noise is that of a full batch, whatever n is."""
    import torch
    n = len(codes)
    codes = np.concatenate([codes, np.repeat(codes[:1], BATCH - n, 0)]) if n < BATCH else codes
    torch.manual_seed(seed)
    if dev == "cuda":
        torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        o = tok.decode_tokens(torch.from_numpy(codes.astype(np.int64)).to(dev).view(BATCH, 14, 14), timesteps=STEPS, scheduler=sched)[:n].float()
    if not torch.isfinite(o).all():
        raise SystemExit("non-finite pixels")
    return o


def paint_all(tok, sched, codes: np.ndarray, seeds, dev: str, small: int):
    """(m, 196) -> (m, 12, small, small), on the processor whatever painted them: batches of 32, one seed each, brought back to `small` pixels."""
    import torch
    assert len(seeds) == -(-len(codes) // BATCH)
    return torch.cat([B.back(paint(tok, sched, codes[i * BATCH:(i + 1) * BATCH], s, dev).cpu(), small) for i, s in enumerate(seeds)])


def save(p: Path, x) -> None:
    q = p.with_suffix(f".tmp{os.getpid()}")
    with open(q, "wb") as f:
        np.save(f, x)
    os.replace(q, p)


def true_pixels(P, t: str, w: np.ndarray, dev: str):
    """(n * dates, 12, side, side), before standardization, of places w."""
    import torch
    return E.native(t, torch.from_numpy(np.stack([P.item(t, int(r), 0, int(y), int(x))[0] for r, y, x in w]).astype(np.int32)).to(dev))


def cmd_encode(a) -> int:
    import torch
    t, dev = a.task, "cpu" if a.expect_gpu == "none" else "cuda"
    gpu = "cpu" if dev == "cpu" else F.card(a.expect_gpu)
    if dev == "cpu" and not a.few:
        raise SystemExit("the whole set needs a card")
    out = IMG / f"{t}_{a.split}"
    if (out / "codes.json").exists():
        print("encoded already")
        return 0
    (out / "parts").mkdir(parents=True, exist_ok=True)
    W, D, P = places(t, a.split, a.few), K.TokData(a.split, (t,)), K.Data0(a.split, (t,))
    tok, _ = tokenizer(dev)
    strict()
    n = 8 if a.few else 64
    pick = np.random.default_rng(28).choice(len(W), min(n, len(W)), replace=False)
    have = codes_of(tok, true_pixels(P, t, W[pick], dev)).reshape(len(pick), -1)
    want = np.stack([D.tokens(t, D.view(t, int(r), 0, int(y), int(x))).reshape(-1) for r, y, x in W[pick]])
    first = {"pictures": len(pick), "equal": float((have == want).mean()), "another picture's": float((have == np.roll(want, 1, 0)).mean())}
    first["ok"] = first["equal"] >= (0.98 if dev == "cpu" else 0.999) and first["another picture's"] < 0.05
    print("the normal tokens again:", json.dumps(first), flush=True)
    if not first["ok"]:
        raise SystemExit("the pixels do not give back the stored normal tokens: nothing is written")
    t0, step, done = time.time(), 64, 0
    names = [(lo, out / "parts" / f"codes_{lo:07d}.npz") for lo in range(0, len(W), PART)]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2 if dev == "cpu" else 8) as ex:
        for lo, f in names:
            if f.exists():
                continue
            nor, fin = [], []
            hi = min(lo + PART, len(W))
            size = step // FRAMES[t] or 1
            read = [ex.submit(true_pixels, P, t, W[i:min(i + size, hi)], "cpu") for i in range(lo, hi, size)]
            for r in read:
                x = r.result().to(dev)
                nor.append(codes_of(tok, x)), fin.append(E.join(codes_of(tok, E.quarters(x))))
            q = f.with_suffix(f".tmp{os.getpid()}.npz")
            np.savez(q, normal=np.concatenate(nor).reshape(hi - lo, FRAMES[t], 196), finer=np.concatenate(fin).reshape(hi - lo, FRAMES[t], 784))
            os.replace(q, f)
            done += 5 * FRAMES[t] * (hi - lo)
            print(f"{t} {a.split}: {hi} of {len(W)} pictures, {done / (time.time() - t0):.0f} encodes a second", flush=True)
    z = [np.load(f) for _, f in names]
    r = {"task": t, "split": a.split, "few": a.few, "pictures": len(W), "frames": FRAMES[t], "gpu": gpu, "when": F.now(), "code": STAMP, "normal_tokens_again": first}
    if a.stored_finer:                                                        # TOF's own finer tokens of the same unturned views
        d = Path(a.stored_finer) / f"{t}_{a.split}"
        v = np.load(d / "views.npy")
        at, tk = {tuple(map(int, q[[1, 3, 4]])): i for i, q in enumerate(v) if q[2] == 0}, F.Array(d / "tokens.npy")
        fin = np.concatenate([q["finer"] for q in z])
        both = [(i, at[tuple(map(int, w))]) for i, w in enumerate(W) if tuple(map(int, w)) in at]
        both = both[:: max(1, len(both) // 512)]
        eq = [float((fin[i] == tk.read(j)).mean()) for i, j in both]
        if len(both) < (1 if a.few else 64):
            raise SystemExit(f"only {len(both)} pictures shared with TOF: no check")
        no = [float((fin[i] == tk.read((j + 1) % tk.n)).mean()) for i, j in both]      # the next stored view: another turn or another picture
        r["finer_tokens_again"] = {"pictures": len(both), "equal": float(np.mean(eq)), "another view's": float(np.mean(no)), "ok": bool(np.mean(eq) >= (0.98 if dev == "cpu" else 0.999) and np.mean(no) < 0.05)}
        print("TOF's finer tokens again:", json.dumps(r["finer_tokens_again"]), flush=True)
        if not r["finer_tokens_again"]["ok"]:
            raise SystemExit("other finer tokens than TOF's: stop and ask")
    for name, v in (("places", W), ("normal", np.concatenate([q["normal"] for q in z])), ("finer", np.concatenate([q["finer"] for q in z]))):
        save(out / f"{name}.npy", v)
        r[f"{name}_sha256"] = F.sha(out / f"{name}.npy")
    F.put(out / "codes.json", r)
    print("written", out, flush=True)
    return 0


def codes(t: str, split: str) -> tuple:
    d = IMG / f"{t}_{split}"
    m = json.loads((d / "codes.json").read_text())
    if m["code"] not in SAME_TOKENS or any(F.sha(d / f"{k}.npy") != m[f"{k}_sha256"] for k in ("places", "normal", "finer")):
        raise SystemExit(f"{d}: not the files its record names, or another version's")
    return m, *(np.load(d / f"{k}.npy") for k in ("places", "normal", "finer"))


def cmd_speed(a) -> int:
    """TF32 may be used if, with the same noise, it moves the picture by less than 1% of what another noise does (squared differences)."""
    import torch
    F.card(a.expect_gpu)
    if (IMG / "speed.json").exists():
        print("measured already")
        return 0
    _, _, nor, _ = codes("pastis", "val")
    z = nor.reshape(-1, 196)[:: max(1, nor.shape[0] * nor.shape[1] // 256)][:256]
    tok, sched = tokenizer("cuda")
    out, sec = {}, {}
    for name, tf, base in (("warm", False, 0), ("full", False, 0), ("tf32", True, 0), ("another noise", False, 500)):
        strict(tf)
        torch.cuda.synchronize()
        t0 = time.time()
        out[name] = torch.cat([paint(tok, sched, z[i:i + BATCH], seed_of("TI1", "pastis", "val", 900000 + base + i // BATCH), "cuda").cpu() for i in range(0, len(z), BATCH)])
        sec[name] = (time.time() - t0) / len(z)
    d = lambda k: float(((out[k] - out["full"]).double() ** 2).mean())
    r = {"pictures": len(z), "seconds_a_decode": {k: sec[k] for k in ("full", "tf32")}, "tf32_moves": d("tf32"), "another_noise_moves": d("another noise"), "same_again": d("warm"),
         "when": F.now(), "code": STAMP}
    r["share"] = r["tf32_moves"] / r["another_noise_moves"]
    r["tf32"] = bool(r["share"] < LIMIT and r["another_noise_moves"] > 0)
    F.put(IMG / "speed.json", r)
    print("speed", json.dumps(r), flush=True)
    return 0


def pictures(tok, sched, arm: str, t: str, split: str, nor: np.ndarray, fin: np.ndarray, first: int, dev: str) -> np.ndarray:
    """The pictures of one file: codes (n, dates, 196) and (n, dates, 784) -> (n, dates, 12, side, side); `first` is the file's first batch number. TI4: the sum of its three new decodes."""
    s, f, n = SIDE[t], FRAMES[t], len(nor)
    if arm == "TIF":
        q = np.moveaxis(fin.reshape(n * f, 2, 14, 2, 14), 3, 2).reshape(-1, 196)      # upper left, upper right, lower left, lower right of each picture
        x = paint_all(tok, sched, q, [seed_of(arm, t, split, first + i) for i in range(-(-len(q) // BATCH))], dev, s // 2)
        x = x.view(n * f, 4, 12, s // 2, s // 2)
        x = B.join([x[:, j] for j in range(4)])
    else:
        q, m = nor.reshape(-1, 196), -(-n * f // BATCH)
        x = sum(paint_all(tok, sched, q, [seed_of(arm, t, split, first + j * m + i) for i in range(m)], dev, s) for j in range(NOISES[arm]))
    return x.view(n, f, 12, s, s).cpu().numpy()


def cmd_decode(a) -> int:
    import torch
    t, arm, dev = a.task, a.arm, "cpu" if a.expect_gpu == "none" else "cuda"
    gpu = "cpu" if dev == "cpu" else F.card(a.expect_gpu)
    out = IMG / f"{t}_{a.split}"
    if (out / f"{arm}.json").exists():
        print("decoded already")
        return 0
    m, W, nor, fin = codes(t, a.split)
    if dev == "cpu" and not m["few"]:
        raise SystemExit("the whole set needs a card")
    if a.fake and (dev != "cpu" or not m["few"]):
        raise SystemExit("the stand-in is for the CPU checks")
    tf32 = dev == "cuda" and json.loads((IMG / "speed.json").read_text())["tf32"]
    one = None
    if arm == "TI4":
        if not (out / "TI1.json").exists():
            raise SystemExit("TI4 is made from TI1's pictures: decode those first")
        one = F.Array(out / "TI1.npy")
    tok, sched = tokenizer(dev, a.fake)
    strict(tf32)
    n, s, fr, part = len(W), SIDE[t], FRAMES[t], (32 if t == "pastis" else 128)      # a file: 224 dates or 128 cuts, whole batches of 32 but for the last
    per = {"TI1": 1, "TIF": 4, "TI4": 3}[arm] * part * fr // BATCH
    P, prog = out / f"{arm}.part", out / f"{arm}.progress"
    shape = (n, *((fr,) if t == "pastis" else ()), 12, s, s)
    start = int(json.loads(prog.read_text())["pictures"]) if prog.exists() and P.exists() and json.loads(prog.read_text())["key"] == [STAMP, m["normal_sha256"], m["finer_sha256"], tf32] else 0
    x = np.lib.format.open_memmap(P, mode="r+" if start else "w+", dtype=np.float16, shape=shape)
    t0 = time.time()
    for lo in range(start, n, part):
        hi = min(lo + part, n)
        z = pictures(tok, sched, arm, t, a.split, nor[lo:hi], fin[lo:hi], lo // part * per, dev)
        if one is not None:
            z = (z + np.stack([one.read(i) for i in range(lo, hi)]).reshape(z.shape).astype(np.float32)) / 4
        if np.abs(z).max() > 6e4:
            raise SystemExit("too large for 16-bit floats")
        x[lo:hi] = z.reshape(hi - lo, *shape[1:])
        if (lo // part) % 8 == 7 or hi == n:
            x.flush()
            F.put(prog, {"pictures": hi, "key": [STAMP, m["normal_sha256"], m["finer_sha256"], tf32]})
            k = (hi - start) * fr * {"TI1": 1, "TIF": 4, "TI4": 3}[arm]
            print(f"{t} {a.split} {arm}: {hi} of {n} pictures, {(time.time() - t0) / k:.4f} s a decode", flush=True)
    del x
    os.replace(P, out / f"{arm}.npy")
    # the error against the true pixels, every 50th picture
    from eo.geobench import s2 as G
    ten, D, A = [list(G.ORDER).index(b) for b in G.PASTIS_BANDS], K.Data0(a.split, (t,)), F.Array(out / f"{arm}.npy")
    ix = list(range(0, n, 50 if n > 500 else max(1, n // 16)))
    true = np.stack([G.standardize(true_pixels(D, t, W[i:i + 1], "cpu")).numpy().reshape(fr, 12, s, s)[:, ten] for i in ix])
    mine = np.stack([A.read(i).reshape(fr, 12, s, s)[:, ten] for i in ix]).astype(np.float32)
    e = {"pictures": len(ix), "squared_error": float(((mine - true) ** 2).mean()), "another picture's": float(((np.roll(mine, 1, 0) - true) ** 2).mean())}
    e["ok"] = e["squared_error"] < 0.5 * e["another picture's"]
    print(f"{t} {a.split} {arm} error:", json.dumps(e), flush=True)
    if not e["ok"] and not a.fake:
        raise SystemExit("the pictures are not those of their places: stop and ask")
    F.put(out / f"{arm}.json", {"task": t, "split": a.split, "arm": arm, "few": m["few"], "fake": a.fake, "pictures": n, "gpu": gpu, "tf32": tf32, "seconds": time.time() - t0, "error": e, "when": F.now(), "code": STAMP,
                                "places_sha256": m["places_sha256"], "codes_sha256": {k: m[f"{k}_sha256"] for k in ("normal", "finer")}, "bytes": (out / f"{arm}.npy").stat().st_size})
    prog.unlink()
    print("written", out / f"{arm}.npy", flush=True)
    return 0


ONE_STEP = """
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np, torch, rebuilt_four_train as R
z, t, dev = np.load(sys.argv[2]), sys.argv[3], sys.argv[4]
x, y = (torch.from_numpy(z[k]).to(dev) for k in "xy")
net = R.F.build((t,), 42).to(dev).train()
with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
    o = net(t, R.F.standard(t, x))
loss = R.F.loss_of(t, o, y)
loss.backward()
print(json.dumps({"loss": float(loss.detach()), "gradients reach": {k: any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in v.parameters()) for k, v in (("encoder", net.encoder), ("decoder", net.heads))}, "device": str(o.device), "code": R.CODE}))
"""


def cmd_try(a) -> int:
    """The steps that only a card can show, on a few validation pictures (64 cuts, or 9 series of 7 dates, spread over the set), before hours go into the whole set. No picture is kept."""
    import torch
    from eo.geobench import s2 as G
    t, dev = a.task, "cpu" if a.expect_gpu == "none" else "cuda"
    gpu = "cpu" if dev == "cpu" else F.card(a.expect_gpu)
    m, W, nor, fin = codes(t, "val")
    if a.fake and (dev != "cpu" or not m["few"]):
        raise SystemExit("the stand-in is for the CPU checks")
    k, s, f, D = min(9 if t == "pastis" else 64, len(W)), SIDE[t], FRAMES[t], K.Data0("val", (t,))
    pick = np.linspace(0, len(W) - 1, k).astype(int)
    W, nor, fin = W[pick], nor[pick], fin[pick]
    ten = [list(G.ORDER).index(b) for b in G.PASTIS_BANDS]
    true = np.stack([G.standardize(true_pixels(D, t, W[i:i + 1], "cpu")).numpy().reshape(f, 12, s, s)[:, ten] for i in range(k)])
    tok, sched = tokenizer(dev, a.fake)
    strict(dev == "cuda" and json.loads((IMG / "speed.json").read_text())["tf32"])
    r, z = {"task": t, "pictures": k, "gpu": gpu, "fake": a.fake, "code": STAMP}, {}
    for arm in ARMS:
        t0 = time.time()
        z[arm] = pictures(tok, sched, arm, t, "val", nor, fin, 0, dev)
        sec = (time.time() - t0) / (k * f * {"TI1": 1, "TIF": 4, "TI4": 3}[arm])
        z[arm] = ((z[arm] + z["TI1"]) / 4 if arm == "TI4" else z[arm]).astype(np.float16)
        e = lambda x: float(((x[:, :, ten].astype(np.float32) - true) ** 2).mean())
        r[arm] = {"squared_error": e(z[arm]), "another picture's": e(np.roll(z[arm], k // 2, 0)), "seconds_a_decode": sec}
    keep = IMG / f"try_{t}.{os.getpid()}.npz"                                 # in a process of its own: the maker's modules have replaced parts of terramind_four that the training needs as they are
    np.savez(keep, x=z["TIF"][:4].reshape(-1, *((f,) if t == "pastis" else ()), 12, s, s), y=np.stack([D.item(t, int(q[0]), 0, int(q[1]), int(q[2]))[1] for q in W[:4]]))
    q = subprocess.run([sys.executable, "-c", ONE_STEP, str(HERE), str(keep), t, dev], capture_output=True, text=True)
    keep.unlink()
    if q.returncode:
        raise SystemExit("the training cannot read them: " + q.stderr[-1500:])
    r["training"] = json.loads(q.stdout.strip().splitlines()[-1])
    r["ok"] = bool(np.isfinite(r["training"]["loss"]) and all(r["training"]["gradients reach"].values()) and (a.fake or all(r[q]["squared_error"] < 0.5 * r[q]["another picture's"] for q in ARMS)))
    print("a few pictures:", json.dumps(r), flush=True)
    if not r["ok"]:
        raise SystemExit("these pictures are not those of their places, or the training cannot read them: stop and ask")
    F.put(IMG / f"try_{t}.json", r | {"when": F.now()})
    return 0


def pretended_card() -> dict:
    """P8: torch's fake tensors stand for a card's, on a machine without one: whatever leaves the decoder on a card must reach the averaging without mixing devices (control: the first version's line does mix them)."""
    global paint
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    r, own = {}, paint
    try:
        paint = lambda tok, sched, codes, seed, dev: torch.zeros((len(codes), 12, 224, 224), device=dev)
        with FakeTensorMode():
            for side in (224, 128, 112, 64):
                r[f"to {side}"] = str(paint_all(None, None, np.zeros((40, 196), np.uint16), [0, 1], "cuda", side).device)
            try:
                B.back(paint(None, None, np.zeros((2, 196)), 0, "cuda"), 128)
                r["ctrl, the first version's line"] = "went through"
            except RuntimeError as e:
                r["ctrl, the first version's line"] = "refused: " + str(e)[:120]
    finally:
        paint = own
    return {"ok": all(v == "cpu" for q, v in r.items() if q.startswith("to ")), "ctrl": r["ctrl, the first version's line"].startswith("refused") and "device" in r["ctrl, the first version's line"], **r}


def cmd_gate(a) -> int:
    """P3 and P8. P3: on C0's stored codes and seeds this path gives C0's pictures (control: another noise), and every token paints its own place (control: two quarters exchanged). CPU, about 10 minutes."""
    global BATCH
    import torch
    r = {}
    rng = np.random.default_rng(5)
    for t in TASKS:                                                           # places, with the stand-in
        n, f, s = 3, FRAMES[t], SIDE[t]
        nor, fin = rng.integers(0, 15360, (n, f, 196)), rng.integers(0, 15360, (n, f, 784))
        tok, _ = tokenizer("cpu", True)
        x = {k: pictures(tok, None, k, t, "val", nor, fin, 0, "cpu") for k in ARMS}
        at = lambda side: ((np.arange(side) + 0.5) * s / side).astype(int)    # the native pixel under each token's middle
        shade = lambda c, side: Blocks.shade(torch.from_numpy(c.reshape(n * f, side, side))).numpy().reshape(n, f, 12, side, side)
        near = lambda v, c, side, tol: float((np.abs(v[..., at(side)[:, None], at(side)[None]] - shade(c, side)) < tol).mean())
        swapped = E.join(np.moveaxis(fin.reshape(n * f, 2, 14, 2, 14), 3, 2).reshape(n * f, 4, 196)[:, [0, 2, 1, 3]].reshape(-1, 196))
        r[t] = {"TI1": near(x["TI1"], nor, 14, .3), "TI4, three": near(x["TI4"] / 3, nor, 14, .3), "TIF": near(x["TIF"], fin, 28, .3), "ctrl, quarters exchanged": near(x["TIF"], swapped, 28, .3),
                "ctrl, the next picture's": near(np.roll(x["TI1"], 1, 0), nor, 14, .3)}
        again = pictures(tok, None, "TI1", t, "val", nor, fin, 0, "cpu"), pictures(tok, None, "TI1", t, "val", nor, fin, 1, "cpu")
        r[t] |= {"the same again": bool(np.array_equal(again[0], x["TI1"])), "ctrl, the next file's noise": not np.array_equal(again[1], x["TI1"])}
    seeds = [seed_of(k, t, s, i) for k in ARMS for t in TASKS for s in SPLITS for i in (0, 999999)]
    r["every batch its own noise"] = len(set(seeds)) == len(seeds) == len(set(x // 10 ** 6 for x in seeds)) * 2
    z, BATCH = np.load(B.OUT / "pastis" / "000.npz"), 1                       # C0 decoded one picture at a time
    tok, sched = tokenizer("cpu")
    strict()
    one = lambda c, seeds, side: paint_all(tok, sched, c, seeds, "cpu", side).numpy()
    c = z["codes"].reshape(5, 196)
    a1, other = one(c[:1], [0], 128)[0], one(c[:1], [77], 128)[0]
    q = one(c[1:], [1, 2, 3, 4], 64)
    fine = np.concatenate([np.concatenate([q[0], q[1]], -1), np.concatenate([q[2], q[3]], -1)], -2)
    m = lambda u, v: float(np.abs(u - v).max())
    r["C0"] = {"normal": m(a1, z["normal"]), "finer": m(fine, z["finer"]), "ctrl, another noise": m(other, z["normal"])}
    ok = all(min(r[t][k] for k in ("TI1", "TI4, three", "TIF")) > 0.95 and r[t]["the same again"] for t in TASKS) and r["every batch its own noise"] and max(r["C0"]["normal"], r["C0"]["finer"]) < 1e-3
    ctrl = all(max(r[t]["ctrl, quarters exchanged"], r[t]["ctrl, the next picture's"]) < 0.7 and r[t]["ctrl, the next file's noise"] for t in TASKS) and r["C0"]["ctrl, another noise"] > 0.05
    r["P8"] = pretended_card()
    ok, ctrl = ok and r["P8"]["ok"], ctrl and r["P8"]["ctrl"]
    r |= {"ok": bool(ok), "ctrl": bool(ctrl), "code": STAMP, "when": F.now()}
    F.put(Path(os.environ.get("TI_OUT", "/data/enric/reports/paper_c/thread1/tm_shared/tmft4_rebuilt")) / "gate_make.json", r)
    print("P3 and P8", json.dumps(r))
    return 0 if ok and ctrl else 1


def main() -> int:
    p = argparse.ArgumentParser()
    q = p.add_subparsers(dest="cmd", required=True)
    for c in ("encode", "decode"):
        s = q.add_parser(c)
        s.add_argument("--task", choices=TASKS, required=True)
        s.add_argument("--split", choices=SPLITS, required=True)
        s.add_argument("--expect-gpu", required=True)
        if c == "encode":
            s.add_argument("--few", action="store_true")
            s.add_argument("--stored-finer", default="")
        else:
            s.add_argument("--arm", choices=ARMS, required=True)
            s.add_argument("--fake", action="store_true")
    s = q.add_parser("try")
    s.add_argument("--task", choices=TASKS, required=True)
    s.add_argument("--expect-gpu", required=True)
    s.add_argument("--fake", action="store_true")
    q.add_parser("speed").add_argument("--expect-gpu", required=True)
    q.add_parser("gate")
    a = p.parse_args()
    return {"gate": cmd_gate, "encode": cmd_encode, "decode": cmd_decode, "speed": cmd_speed, "try": cmd_try}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
