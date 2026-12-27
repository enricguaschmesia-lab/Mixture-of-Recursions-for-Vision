#!/usr/bin/env python
"""Paper C: does writing the three levels one after another make them agree? One new arm on MM-5B, beside terramind_ft_codes.py's:

    O_lin   our pretrained decoder, every weight trained, one linear layer per level that names classes                (terramind_ft_linear.py)
    O_code  the same, each linear layer names one of our 4,375 map codes, every code on its own                         (terramind_ft_codes.py)
    O_seq   the same codes one after another, L1, L2, L3: a code is named from the token before it, and so knows every code before   (new, here)
    S       our own way: adapters, the same sequence, 8 votes                                                                         (stored)
The training loop is O_code's, the very function. Swapped in are the inputs (a crop's stored map codes follow its image tokens), the place where a code
is named, and how codes are written: one after another, from the image tokens alone. The rule was written before any run (plan, Section 28).

    ref                                       CPU, `.venv`  our repo's own dataset and model on a few crops, for Q1 and Q2
    gate                                      CPU  Q1-Q13, each with a control that must fail
    cost    --expect-gpu CARD                 20 steps on training crops, half against full precision, sequences a second; from it the hours and the cuts
    next                                      CPU  the next step for the card, or ALL, or why the arm waits
    train   --lr X --seed S --expect-gpu CARD               (--smoke gpu|cpu)
    foreign --run R --expect-gpu CARD         selection crops: do L2 and L3 follow another crop's L1 map?
    predict --run R --save score|loss --expect-gpu CARD     the test crops, for the chosen runs of the finished arm; needs sequence/GO_TEST
    write   --job FOLDER                      the writing itself, on a card: a process that the three above start, end when it hangs, and start again
    apart   --run R --save score|loss --expect-gpu CARD     O_code's stored draws as maps, for its single draws and its joint vote
    count, read                               CPU  (JOBS processes)
Q1 the training sequences are the ones our own dataset writes, coarse to fine: rows, places, targets (control: another order of the levels)
Q2 the network gives our repo's own hidden states on the whole sequence (control: another crop's codes)
Q3 the loss is O_code's: from the states, by hand; a cell without a label changes nothing (control: every cell weighted alike)
Q4 no code sees itself or a later one (control: an earlier one changes the scores)
Q5 writing step by step gives the scores of one pass over the written sequence, at every step (control: another crop's stored states)
Q6 a seed repeats the draws, they follow planted probabilities, the first sequence holds the most probable codes (control: another seed); a writing whose process
   stops in the middle and is started again gives the same codes as one that does not (controls: another seed, a batch under another batch's random numbers);
   every batch has one shape: the last one is filled up with other crops, whose codes are not returned
Q7 do the finer levels follow L1: both measures read 1 on a writer that keeps to it, 0 on one that ignores it, one half on half of each (control: swapped)
Q8 the order of the runs, the cuts from the measured hours, test maps only for the finished arm (control: one run short)
Q9 every sentence from planted numbers, true of thousands of random intervals (control: another case's)
Q10 a run stopped after an epoch and resumed ends at the same weights (control: the other seed)
Q11 the maps written for reading give the scores the run itself read (control: another crop's image). Q10's and Q11's small runs and Q6 use the network's first three layers
Q12 the counts give Section 21's stored numbers on our own way's maps, scene by scene, and its sequences follow their L1 map (control: its levels drawn apart)
Q13 the card's check, the same lines in small on the processor: everything but the hours passes (its own controls: one complete pass behind the next crop's codes,
   and the most probable sequences where drawn ones belong)
"""
import argparse
import functools
import hashlib
import itertools
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

_B = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
OUT = Path(os.environ.get("TMFT_SEQ_OUT", str(_B / "sequence")))
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np                                                                    # noqa: E402
import terramind_ft_codes as K                                                        # noqa: E402

L, S = K.L, K.S
CODE = hashlib.sha256(Path(__file__).read_bytes() + K.CODE.encode()).hexdigest()
O_CODE = {"network": K.network, "state": K.state, "chosen": K.chosen, "swap": L.swap, "out": K.OUT, "code": K.CODE}      # O_code's own, before parts are swapped
LV, G, N, DRAWS, SAVES, SEEDS = K.LV, K.G, K.N, K.DRAWS, K.SAVES, (42, 43)
NAME, FILE = "ours_sequence_lr{:g}_s{}", {"score": "top", "loss": "best"}
BLOCK, S2 = G + 2, 15360 + 2                                                          # a block: start token, 196 codes, end token
EO, BO = S2 + N, {k: S2 + N + k for k in LV}                                          # our table: the S2 block's rows, the codes', EO_MAP's, each level's BO_MAP
READ = {k: slice(BLOCK * k, BLOCK * k + G) for k in LV}                               # a code is named from the token before it
UNCUT, LIMIT = 8.0, 10.0                                                              # hours in all: up to the first nothing is cut
FULL, CUT = S.DEPTH, int(os.environ.get("TMFT_LAYERS", 0))                            # CUT: the gate's smoke runs keep the first few layers only
OTHER, NEAR, FAR, DRAWN = 2.0, 0.25, 0.1, 4                                            # the card's check. % of the codes that need not be one complete pass's best; nats, and the % of them that may lie further
                                                                                      # behind its best; standard errors for draws. Measured on 27 December, 128 training crops, the card's half precision against
                                                                                      # full precision: 0.72% and 0.007%. Two half-precision runs may differ somewhat more
ROWS, MANY = 298, 48 * 9                                                              # sequences written at once: beside the optimizer (a sixth of the selection crops), and without it


# ------------------------------------------------------------------------------------------------------- the sequence
def base_ids() -> list:
    """The base's id of every row of our table. The three maps share their codes and their end token."""
    from eo.data import map_vocab as MV
    from eo.data import mm5b_dataset as M
    first, bo, eo = S.our_ids()
    lay = MV.for_total(85680)
    b = [lay.map_block(M.ARM, M.LEVEL_TASK[k], range(G)) for k in LV]                 # start token, the codes 0 to 195, end token
    code, end = b[0][1], b[0][-1]
    if any(q[1:] != [*range(code, code + G), end] for q in b) or len({q[0] for q in b}) != 3 or lay.map_block(M.ARM, M.LEVEL_TASK[3], range(N - G, N))[1:-1] != [*range(code + N - G, code + N)]:
        raise SystemExit("the levels' blocks are not what this arm expects")
    return [*range(first, first + 15360), bo, eo, *range(code, code + N), end, *(q[0] for q in b)]


def network(TF, seed: int, target: str = "codes", pretrained: bool = True):
    """O_code's network with its first weights. The table also holds the rows that a map block uses, as the base has them."""
    import torch
    S.DEPTH = FULL
    m = O_CODE["network"](TF, seed, target, pretrained)
    if CUT:
        m.encoder.layers, S.DEPTH = m.encoder.layers[:CUT], CUT
    new = torch.empty(N + 4, S.DIM).normal_(0.0, S.STD)
    if pretrained:
        from safetensors import safe_open
        with safe_open(S.N6 / "model.safetensors", "pt") as f:                        # its sha256 was checked when the encoder was loaded
            t = f.get_tensor(next(k for k in f.keys() if "embed_tokens" in k))
        new = t[base_ids()[S2:]].clone()
    table = torch.nn.Embedding(S2 + N + 4, S.DIM)
    table.weight.data = torch.cat([m.encoder.embed_tokens.weight.data, new])
    m.encoder.embed_tokens = table
    return m


def tokens(x):
    """(B, 4, 14, 14), the image's codes and the three maps' -> (B, 792) rows of our table."""
    import torch
    b = len(x)
    one = lambda v: x.new_full((b, 1), v)
    z = [one(15360), x[:, 0].reshape(b, G), one(15361)]
    for k in LV:
        z += [one(BO[k]), S2 + x[:, k].reshape(b, G), one(EO)]
    return torch.cat(z, 1)


def forward(m, x, source: str = "tokens") -> dict:
    """level -> (B, 196, DIM): the last layer's normed states from which its codes are named."""
    h = m.encoder.states(tokens(x))[-1]
    return {k: h[:, READ[k]] for k in LV}


def scores(m, f: dict) -> dict:
    """level -> (B, 4375, 196), by O_code's linear layers."""
    return {k: m.levels[f"L{k}"].cells([h]).flatten(2) for k, h in f.items()}


stored = functools.lru_cache(None)(lambda tok: K.Codes(tok))


def with_maps(TF):
    """terramind_ft's data; an image is a crop's S2 codes followed by its three stored maps' codes, turned alike."""
    class Data(TF.Data):
        def image(self, view: int) -> np.ndarray:
            return np.stack([super().image(view), *(stored(TF.PX.TOK)([view], k).reshape(14, 14) for k in LV)])
    return Data


def swap(*_):
    """O_code's loop reads this arm's inputs and states."""
    TF = O_CODE["swap"]()
    if TF.Data.__qualname__ == "Data":
        TF.PlainData, TF.Data = TF.Data, with_maps(TF)
    TF.forward = forward
    TF.SAVE_EVERY = 1                                                                 # an epoch takes 8 minutes here, and this card stops now and then
    return TF


# --------------------------------------------------------------------------------------------------------- the writing
def turn(x, cos, sin):
    import torch
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class Stored:
    """Our decoder one token at a time, for many sequences at once. The keys and values of the tokens before are kept, so a token costs one token's work. That is so little for a card
    that the program sets the speed, and a layer is made of few operations: its norms' weights and the scales 1/8 and 1/64 are multiplied into its matrices once, queries, keys and
    values come from one product, and a token's place turns the matrices of all layers at once, not each layer's queries and keys."""

    def __init__(self, encoder, rows: int, dtype, dev):
        import torch
        self.E, self.n, self.t, qkv, self.rest = encoder, rows, 0, [], []
        f = torch.outer(torch.arange(4 * BLOCK, device=dev).float(), 1.0 / S.THETA ** (torch.arange(0, 64, 2, device=dev).float() / 64))
        self.cos, self.sin = (g(torch.cat([f, f], -1)) for g in (torch.cos, torch.sin))
        self.kept = torch.empty(S.DEPTH, rows * S.KV, 4 * BLOCK, 2, 64, dtype=dtype, device=dev)          # of every place its key and its value, side by side
        for b in encoder.layers:
            A, M, first, second = b.self_attn, b.mlp, b.input_layernorm.weight, b.post_attention_layernorm.weight
            q, k, v = ((A[p].weight * first).view(S.KV, -1, 64, S.DIM) for p in ("q_proj", "k_proj", "v_proj"))
            qkv.append(torch.cat([q / 8, k, v], 1))                                   # three heads share a key and a value: (3, 3 + 1 + 1, 64, DIM)
            self.rest.append([z.to(dtype).T for z in (A["o_proj"].weight, torch.cat([M["gate_proj"].weight, M["up_proj"].weight / 64]) * second, M["down_proj"].weight)])
        self.a = torch.stack(qkv)
        self.b = torch.cat([-self.a[..., 32:, :], self.a[..., :32, :]], -2)           # turn(x) = x cos + (-second half, first half) sin
        self.b[:, :, 4] = 0                                                           # a value is not turned
        self.c, self.s = (q[:, None, :, None].repeat(1, 5, 1, 1) for q in (self.cos, self.sin))
        self.c[:, 4] = 1
        self.now, self.w, self.h = torch.empty_like(self.a), torch.empty_like(self.a, dtype=dtype), torch.empty(rows, S.DIM, dtype=dtype, device=dev)
        self.layers = [(w.view(-1, S.DIM).T, z, *r) for w, z, r in zip(self.w, self.kept, self.rest)]

    def start(self, ids, w: int):
        """(b, j) ids, the first tokens of b crops -> the last one's normed state (b, DIM), by the network's own layers. What is kept of a crop is kept for each of its w sequences."""
        import torch
        (b, j), out = ids.shape, []
        cos, sin, kept = self.cos[:j], self.sin[:j], self.kept.view(S.DEPTH, b, w, S.KV, -1, 2, 64)[:, :, :, :, :j]
        with torch.autocast("cuda", dtype=torch.float16, enabled=ids.is_cuda):
            for o in range(0, b, 64):
                x = self.E.embed_tokens(ids[o:o + 64])
                for i, layer in enumerate(self.E.layers):
                    h = layer.input_layernorm(x)
                    k, v = (layer.self_attn[p](h).view(len(x), j, S.KV, 64).transpose(1, 2) for p in ("k_proj", "v_proj"))
                    kept[i, o:o + 64, :, :, :, 0], kept[i, o:o + 64, :, :, :, 1] = turn(k, cos, sin)[:, None], v[:, None]
                    x = layer(x, cos, sin)
                out.append(self.E.norm(x[:, -1]))
        self.t = j
        return torch.cat(out)

    def __call__(self, ids):
        """(n, 1) ids, the next token of every sequence -> its normed state (n, DIM)."""
        import torch
        import torch.nn.functional as F
        n, t, x = self.n, self.t, self.E.embed_tokens(ids[:, 0])
        unit = lambda x: torch.mul(x, (x * x).mean(-1, keepdim=True).add_(S.EPS).rsqrt_(), out=self.h)      # a layer's norm; its weight is in the matrices
        self.w.copy_(torch.mul(self.a, self.c[t], out=self.now).addcmul_(self.b, self.s[t]))
        for qkv, kept, o, wide, down in self.layers:
            y = torch.mm(unit(x), qkv).view(n * S.KV, 5, 64)
            kept[:, t] = y[:, 3:]
            past = kept[:, :t + 1]
            share = torch.bmm(y[:, :3], past[:, :, 0].transpose(1, 2)).softmax(-1)
            x = x + torch.mm(torch.bmm(share, past[:, :, 1]).view(n, S.DIM), o)
            gate, up = torch.mm(unit(x), wide).chunk(2, -1)
            x = torch.add(x, torch.mm(F.silu(gate) * up, down), alpha=64)
        self.t += 1
        return self.E.norm(x)


def last_layer(m, k: int, dtype) -> tuple:
    """A level's linear layer: its weight (4375, DIM) and bias."""
    import torch
    c = [q for q in m.levels[f"L{k}"].modules() if isinstance(q, torch.nn.Conv2d)]
    if len(c) != 1 or tuple(c[0].weight.shape) != (N, S.DIM, 1, 1):
        raise SystemExit("a level's head is not one linear layer over the codes")
    return c[0].weight[:, :, 0, 0].to(dtype), c[0].bias.to(dtype)


def draw_one(p, g):
    """(n, N) probabilities -> (n,) drawn codes: torch.multinomial(p, 1), number for number, without its two checks, which wait for the card at every token."""
    import torch
    return (p / torch.empty_like(p).exponential_(1, generator=g)).argmax(-1)


def write(m, image, draws: int = 0, seed: int = 0, given=None, look=None, sign=None):
    """image (B, 14, 14) -> (B, 1 + draws, 3, 196) codes, one after another, L1 to L3: first the sequence of most probable codes, then drawn ones.
    given (B, 196): L1 codes in place of the model's own. look(level, cell, scores, stored) sees every step (Q5). sign() is called when a level is written."""
    import torch
    import torch.nn.functional as F
    b, w, dev = len(image), 1 + draws, image.device
    half = dev.type == "cuda"
    dtype = torch.float16 if half else torch.float32
    with torch.no_grad():
        one = lambda v, n=b: torch.full((n, 1), v, device=dev)
        ids = [one(15360), image.reshape(b, G), one(15361), one(BO[1])] + ([S2 + given, one(EO), one(BO[2])] if given is not None else [])
        ids = torch.cat(ids, 1)
        st = Stored(m.encoder, b * w, dtype, dev)
        h = st.start(ids, w).repeat_interleave(w, 0)
        g, fine, out = torch.Generator(dev).manual_seed(seed), torch.ones((), dtype=torch.bool, device=dev), []
        for k in LV if given is None else LV[1:]:
            (weight, bias), codes = last_layer(m, k, dtype), []
            for i in range(G):
                q = F.linear(h.to(dtype), weight, bias).float()
                fine &= torch.isfinite(q).all()
                if look:
                    look(k, i, q, st)
                c = q.argmax(-1).view(b, w)
                if draws:
                    c[:, 1:] = draw_one(q.view(b, w, N)[:, 1:].reshape(-1, N).softmax(-1), g).view(b, draws)
                codes.append(c)
                if k < 3 or i < G - 1:
                    h = st(S2 + c.view(-1, 1))
            if k < 3:
                st(one(EO, b * w))
                h = st(one(BO[k + 1], b * w))
            out.append(torch.stack(codes, -1))
            if not bool(fine):                                                        # waits for the card, so the sign says that the level is there
                raise SystemExit("non-finite scores while writing")
            if sign:
                sign()
    out = torch.stack(out, 2)
    return out if given is None else torch.cat([given.view(b, 1, 1, G).expand(b, w, 1, G), out], 2)


def batch_seed(seed: int, first: int) -> int:
    """All that a batch's random numbers depend on: the seed its writing was given and the number of its first crop. Not the process, the time or the batches before it."""
    return seed * 100_000 + first


def batch(m, image, i: int, n: int, draws: int, seed: int, given=None, sign=None):
    """The codes of crops i to i + n, one batch of a writing. The last of several is filled up with the first crops, whose codes are thrown away: so every batch has one shape,
    and the card is asked for no shape that its check has not tried."""
    import torch
    at = torch.arange(i, i + n if i else min(n, len(image)), device=image.device) % len(image)
    return write(m, image[at], draws, batch_seed(seed, i), None if given is None else given[at], sign=sign)[:len(image) - i]


def written(m, image, draws: int = 0, seed: int = 0, given=None, rows: int = ROWS):
    """batch() over any number of crops, `rows` sequences at once: on a card by writers(), else here."""
    import torch
    if image.is_cuda or os.environ.get("TMFT_WRITERS"):
        return writers(m, image, draws, seed, given, rows)[0]
    n = max(1, rows // (1 + draws))
    return torch.cat([batch(m, image, i, n, draws, seed, given) for i in range(0, len(image), n)])


TAG = [f"{os.getpid()}"]                                                              # the folder of this command's writing; main() names it after the command


def writers(m, image, draws: int = 0, seed: int = 0, given=None, rows: int = ROWS, quiet: float = 0, plant=None) -> tuple:
    """written() in a process of its own -> (codes, how it went). The TITAN V hangs now and then, most often while it writes, and a program that hangs is lost. This one only writes:
    it gives a sign after every level and leaves a file after every batch. When no sign has come for `quiet` seconds it is ended, and the next one starts the unfinished batch again.
    The folder's name is made from all that decides the codes, so a command that died finds its finished batches again. `plant`: the first process stops for good inside this batch."""
    import shutil
    import signal
    import subprocess
    import torch
    t0, n, card = time.time(), max(1, rows // (1 + draws)), image.is_cuda
    quiet = quiet or (45 if card else 1800)
    w = {"encoder": {k: v.cpu() for k, v in m.encoder.state_dict().items()}} | {f"L{k}": [q.detach().cpu() for q in last_layer(m, k, torch.float32)] for k in LV}
    crops = {"image": image.cpu().numpy()} | ({} if given is None else {"given": given.cpu().numpy()})
    job = {"device": "cuda" if card else "cpu", "card": torch.cuda.get_device_name(0) if card else "cpu", "n": n, "draws": draws, "seed": seed, "plant": plant, "depth": len(m.encoder.layers),
           "threads": torch.get_num_threads(), "code_sha256": CODE}
    h = hashlib.sha256(json.dumps(job).encode())
    for q in (*w["encoder"].values(), *(q for k in LV for q in w[f"L{k}"])):
        h.update(q.contiguous().numpy())
    for q in crops.values():
        h.update(np.ascontiguousarray(q))
    d = OUT / "writing" / TAG[0] / h.hexdigest()[:16]
    d.mkdir(parents=True, exist_ok=True)
    want, sign = [d / f"{i}.npz" for i in range(0, len(image), n)], d / "sign"
    left = lambda: sum(not f.exists() for f in want)
    how, bad, told = {"batches": len(want), "found": len(want) - left(), "starts": 0, "hung": 0}, 0, time.time()
    if left():
        torch.save(w, d / "weights.pt")
        np.savez(d / "crops.npz", **crops)
        (d / "job.json").write_text(json.dumps(job | {"parent": os.getpid()}))
    del w
    while had := left():
        sign.unlink(missing_ok=True)
        how["starts"] += 1
        with open(d / "says", "w") as says:
            p = subprocess.Popen([sys.executable, "-X", "faulthandler", "-u", str(Path(__file__).resolve()), "write", "--job", str(d)], stdout=says, stderr=says)
        t = time.time()
        while p.poll() is None:
            time.sleep(0.1)
            seen = sign.stat().st_mtime if sign.exists() else None                    # none before it has its weights in main memory: up to 3 minutes
            if time.time() - (seen or t) > (quiet if seen else max(quiet, 180)):
                how["hung"] += 1
                p.send_signal(signal.SIGABRT)                                         # it says where it stood, then it is gone
                try:
                    p.wait(20)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                stood = [x.split("/")[-1] for x in (d / "says").read_text().splitlines() if x.startswith("  File")][:2]
                print(f"writing: no sign for {quiet:.0f} s, its process is ended and the next one starts; {len(want) - left()} of {len(want)} batches are there; it stood at {stood}", flush=True)
                break
            if time.time() - told > 180:
                told = time.time()
                print(f"writing: {len(want) - left()} of {len(want)} batches", flush=True)
        else:
            if p.returncode:
                print(f"writing: rc {p.returncode}, {(d / 'says').read_text()[-1500:]}", flush=True)
        bad = bad + 1 if left() == had else 0
        if bad == 8:
            raise SystemExit("eight writing processes in a row left nothing")
    z = [np.load(f) for f in want]
    out = torch.from_numpy(np.concatenate([q["codes"] for q in z]).astype(np.int64)).to(image.device)
    inside = float(sum(q["seconds"] for q in z))
    for f in ("weights.pt", "crops.npz"):                                             # the batches stay until the command has ended well
        (d / f).unlink(missing_ok=True)
    return out, how | {"seconds_in_batches": inside, "seconds_beside": time.time() - t0 - inside, "GB_on_the_card": float(max(q["GB"] for q in z))}


def cmd_write(a) -> int:
    """The process that writers() starts. It needs our decoder and three matrices only, so it is there in seconds."""
    import ctypes
    import torch
    ctypes.CDLL("libc.so.6").prctl(1, 9)                                              # if the process that asked is ended, this one does not stay on the card
    d = Path(a.job)
    job, z = json.loads((d / "job.json").read_text()), np.load(d / "crops.npz")
    if job["code_sha256"] != CODE or os.getppid() != job["parent"]:
        raise SystemExit("another version's job, or nobody waits for it")
    torch.set_num_threads(job["threads"])
    torch.set_float32_matmul_precision("highest")
    S.DEPTH = job["depth"]
    w, sign, m = torch.load(d / "weights.pt", map_location="cpu", weights_only=True), (d / "sign").touch, torch.nn.Module()
    with torch.device("meta"):
        m.encoder = S.network()(False)
        m.encoder.embed_tokens = torch.nn.Embedding(S2 + N + 4, S.DIM)
        m.levels = torch.nn.ModuleDict({f"L{k}": torch.nn.Conv2d(S.DIM, N, 1) for k in LV})
    m.encoder.load_state_dict(w["encoder"], assign=True)
    for k in LV:
        m.levels[f"L{k}"].load_state_dict({"weight": w[f"L{k}"][0][:, :, None, None], "bias": w[f"L{k}"][1]}, assign=True)
    sign()
    if job["device"] == "cuda" and torch.cuda.get_device_name(0) != job["card"]:
        raise SystemExit("another card")
    m = m.to(job["device"]).eval()
    image, given = (torch.from_numpy(z[q]).to(job["device"]) if q in z.files else None for q in ("image", "given"))
    for i in range(0, len(image), job["n"]):
        if (d / f"{i}.npz").exists():
            continue
        t = time.time()

        def level():
            sign()
            if job["plant"] == i and not (d / "planted").exists():
                (d / "planted").touch()
                time.sleep(36000)
        c = batch(m, image, i, job["n"], job["draws"], job["seed"], given, level).cpu().numpy()
        used = 0.0 if job["device"] == "cpu" else (lambda free, total: (total - free) / 2 ** 30)(*torch.cuda.mem_get_info())      # every process on the card
        np.savez(d / "part.npz", codes=c.astype(np.uint16), seconds=time.time() - t, GB=used)
        os.replace(d / "part.npz", d / f"{i}.npz")
        sign()
    return 0


def plan() -> dict:
    """What the card's check has decided: how many sequences are drawn at each save, and whether an epoch is scored on every selection crop."""
    f = OUT / "PLAN.json"
    return json.loads(f.read_text()) if f.exists() else {"draws": {"score": DRAWS, "loss": DRAWS}, "selection_step": 1}


def sweep(TF, m, D, views, images, dev: str, bs: int, seed: int, vote: bool = False, codes=None, many: bool = False) -> dict:
    """What O_code's loop asks of a pass without training. The loss: every code with the stored codes before it, as in training. The best codes: written
    one after another from the image tokens alone. The loop also asks for a vote; none is drawn on the selection crops, and cmd_train takes it out again."""
    import torch
    m.eval()
    s, n, img, ys = dict.fromkeys(LV, 0.0), 0.0, [], []
    with torch.no_grad():
        for i, (x, y) in enumerate(D.batches(views, images, bs=bs)):
            x, y = x.to(dev), y.to(dev)
            img.append(x[:, 0])
            ys.append(y)
            if images is None:
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    o = scores(m, forward(m, x))
                if not all(bool(torch.isfinite(q).all()) for q in o.values()):
                    raise SystemExit("non-finite scores")
                b, w = views[i * bs:(i + 1) * bs], K.labelled(y)
                n += float(w.sum())
                for k, v in K.code_loss(o, {k: torch.from_numpy(codes(b, k)).to(dev) for k in LV}, w).items():
                    s[k] += float(v)
    if dev == "cuda":
        torch.cuda.empty_cache()
    step = plan()["selection_step"]
    c = written(m, torch.cat(img)[::step])[:, 0]
    if dev == "cuda":
        torch.cuda.empty_cache()
    best = {k: c[:, j] for j, k in enumerate(LV)}
    return {"best": best, "loss": {f"L{k}": v / n if n else math.nan for k, v in s.items()}, "y": torch.cat(ys)[::step]} | ({"vote": {k: v[:, None] for k, v in best.items()}} if vote else {})


# ---------------------------------------------------------------------------------------------------------- the runs
def gated() -> None:
    g = json.loads((OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE) or CUT:
        raise SystemExit("the checks have not passed on this version")


def code_arm() -> dict:
    """O_code's choice: its rate is this arm's."""
    r = O_CODE["state"]()
    if "choice" not in r:
        raise SystemExit("WAITS: the arm that names map codes has no choice of rate yet")
    return {"lr": r["choice"], "searched": r["searched"], "runs": O_CODE["chosen"]()}


def finished() -> dict:
    """seed -> this arm's finished run at O_code's rate."""
    lr, out = code_arm()["lr"], {}
    for s in SEEDS:
        p = OUT / "runs" / NAME.format(lr, s) / "done.json"
        if p.exists():
            d = json.loads(p.read_text())
            if d["diverged"]:
                raise SystemExit(f"STOP {d['run']}: the run lost its gradients")
            if not (d["reread_ok"] and d["wrong_image_ok"] and d["top_ok"]):
                raise SystemExit(f"STOP {d['run']}: its saved weights or its wrong-image control failed")
            out[s] = d["run"]
    return out


def state() -> dict:
    """Two seeds at O_code's rate, nothing else."""
    lr, done = code_arm()["lr"], finished()
    left = [s for s in SEEDS if s not in done]
    return {"run": (lr, left[0])} if left else {"choice": lr, "seeds": list(SEEDS)}


def chosen() -> list:
    r = state()
    if "choice" not in r:
        raise SystemExit("the arm is not finished")
    return [NAME.format(r["choice"], s) for s in r["seeds"]]


def steps() -> list:
    """What is left for the card, in order: the check, the two runs, the other crops' L1 maps, the test maps, O_code's draws. The first cut leaves out O_code's
    draws at the lowest-loss save."""
    f, r = OUT / "cost_TITANV.json", state()
    c = json.loads(f.read_text()) if f.exists() else {}
    if not (c.get("ok") is True and c["code_sha256"] == CODE):
        return ["cost"]
    if "run" in r:
        return [f"train --lr {r['run'][0]:g} --seed {r['run'][1]}"]
    runs, draws = chosen(), plan()["draws"]
    return [f"foreign --run {n}" for n in runs if not (OUT / "foreign" / f"{n}.json").exists()] \
        + [f"predict --run {n} --save {s}" for s in SAVES for n in runs if not (OUT / "runs" / n / f"maps_test_{s}" / "metadata.json").exists()] \
        + [f"apart --run {n} --save {s}" for s in SAVES if draws[s] == DRAWS for n in code_runs() if not (OUT / "apart" / f"{n}_{s}" / "metadata.json").exists()]


def cmd_next(a) -> int:
    print((steps() or ["ALL"])[0])
    return 0


def parts() -> None:
    """This arm's parts in O_code's module."""
    K.OUT, K.NAME, K.CODE, K.network, K.scores, K.sweep = OUT, NAME, CODE, network, scores, sweep
    L.swap = swap


def cmd_train(a) -> int:
    """O_code's loop with this arm's parts in it."""
    if not a.smoke:
        gated()
        r = state()
        if (a.lr, a.seed) != tuple(r.get("run", ())) and not (OUT / "runs" / NAME.format(a.lr, a.seed)).exists():
            raise SystemExit(f"not the rule's next run: {r}")
    parts()
    K.gated, K.state = lambda: None, lambda: {"run": (a.lr, a.seed)}
    rc = K.cmd_train(argparse.Namespace(**vars(a), target="codes"))
    f = OUT / "runs" / (NAME.format(a.lr, a.seed) + ("_smoke" if a.smoke else "")) / "done.json"
    if rc == 0 and f.exists():
        d = json.loads(f.read_text())
        if "vote" in d or "note" not in d:                                            # the loop's "vote" held the best codes' map: no vote was drawn
            d.pop("vote", None)
            for q in ("best_reread", "top_reread"):
                d.get(q, {}).pop("vote", None)
            import terramind_ft as TF
            TF.put(f, d | {"note": "best codes, one after another; no vote on the selection crops", "plan": plan(), "loop": O_CODE["code"]})
    return rc


def opened(run: str, save: str, dev: str):
    """A run's network at one of its saves, ready to write."""
    import torch
    TF = swap()
    rd = OUT / "runs" / run
    d = json.loads((rd / "done.json").read_text())
    f = rd / d[f"{FILE[save]}_file"]
    if TF.sha(f) != d[f"{FILE[save]}_sha256"]:
        raise SystemExit("the saved weights are not the run's")
    m = network(TF, d["cfg"]["seed"], pretrained=False)
    m.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    return TF, m.to(dev).eval(), d


def views_of(D, split: str, small: bool) -> np.ndarray:
    v = np.sort(D.v.view[D.v.split == split].to_numpy())
    return v[::K.TINY] if small else v


# ---------------------------------------------------------------------------------------------- does it read its own L1?
def follow(own1, given1, mine, theirs, parent, on) -> dict:
    """On the labelled pixels: how often a finer map fits the L1 map it was given (A), its own L1 map (B), and, written behind its own, the other crop's (C).
    (A - C) / (B - C) is 1 for a writer that follows a foreign map as it follows its own, and 0 for one that never looks at L1."""
    fit = lambda finer, coarse: float((parent[finer.long()] == coarse)[on].double().mean())
    a, b, c = fit(theirs, given1), fit(mine, own1), fit(mine, given1)
    return {"A": a, "B": b, "C": c, "follow": (a - c) / (b - c) if b > c else None}


def cmd_foreign(a) -> int:
    """Selection crops, best-scoring save: L2 and L3 written behind another crop's L1 map."""
    import torch
    import consistency_step6_read as R
    dev = "cpu" if a.smoke == "cpu" else "cuda"
    TF, m, d = opened(a.run, "score", dev)
    gpu = "cpu" if dev == "cpu" else TF.PX.card(a.expect_gpu)
    if not a.smoke and a.run not in chosen():
        raise SystemExit("not a chosen run")
    D = TF.PlainData("tokens")
    v = views_of(D, "val", bool(a.smoke))
    img, y = torch.from_numpy(np.stack([D.image(x) for x in v])).to(dev), torch.from_numpy(np.stack([D.label(x) for x in v])).to(dev)
    sig, draw = R.derangement(len(v), 0), K.Maps(dev, 2 if dev == "cpu" else 0)
    own = written(m, img)[:, 0]
    other = written(m, img, given=own[sig, 0])[:, 0]
    maps = lambda c: {k: draw(c[:, j], k) for j, k in enumerate(LV)}
    p, q, on = maps(own), maps(other), y > 0
    up = {k: torch.from_numpy(x.astype(np.int64)).to(dev) for k, x in TF.parents().items()}
    r = {f"L{k}": follow(p[1], q[1], p[k], q[k], torch.from_numpy(x.astype(np.int64)).to(dev), on) for k, x in ((2, R.P12), (3, R.P1))}
    f = OUT / "foreign"
    f.mkdir(parents=True, exist_ok=True)
    np.savez(f / f"{a.run}.npz", own=own.cpu().numpy().astype(np.uint16), other=other.cpu().numpy().astype(np.uint16), views=v, sig=sig)
    TF.put(f / f"{a.run}.json", {"when": TF.now(), "gpu": gpu, "run": a.run, "crops": len(v), "code_sha256": CODE, **r,
                                 "selection": {f"L{k}": TF.score(K.confusion(p[k], y, up, k)) for k in LV}, "behind_another_L1": {f"L{k}": TF.score(K.confusion(q[k], y, up, k)) for k in LV}})
    print(json.dumps(r), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------------- the test maps
def pack(f: Path, x: np.ndarray) -> None:
    """Many maps in a small file: every crop's compressed on its own."""
    b = [zlib.compress(np.ascontiguousarray(q).tobytes(), 1) for q in x]
    np.savez(f, data=np.frombuffer(b"".join(b), np.uint8), at=np.cumsum([0] + [len(q) for q in b]), shape=np.array(x.shape[1:]))


class Packed:
    """pack()'s file, read crop by crop."""

    def __init__(self, f: Path):
        z = np.load(f)
        self.data, self.at, self.shape = z["data"], z["at"], tuple(z["shape"])

    def __len__(self) -> int:
        return len(self.at) - 1

    def __getitem__(self, i: int) -> np.ndarray:
        return np.frombuffer(zlib.decompress(self.data[self.at[i]:self.at[i + 1]].tobytes()), np.uint8).reshape(self.shape)


def allowed(split: str, run: str, runs: list) -> None:
    if split == "test" and (run not in runs or not (OUT / "GO_TEST").exists()):
        raise SystemExit("test maps are written for the chosen runs of the finished arm only, and need GO_TEST")


def cmd_predict(a) -> int:
    """Best codes, drawn sequences, and best codes from another crop's image. `--smoke` is Q11's: a smoke run's selection crops."""
    import torch
    import consistency_step6_read as R
    dev, split = "cpu" if a.smoke == "cpu" else "cuda", "val" if a.smoke else "test"
    if not a.smoke:
        gated()
        allowed(split, a.run, chosen())
    TF, m, d = opened(a.run, a.save, dev)
    if dev == "cuda":
        TF.PX.card(a.expect_gpu)
    out = OUT / "runs" / a.run / f"maps_{split}_{a.save}"
    if (out / "metadata.json").exists():
        print("done already")
        return 0
    out.mkdir(exist_ok=True)
    D, t0, seed, n = TF.PlainData("tokens"), time.time(), d["cfg"]["seed"], plan()["draws"][a.save]
    v = views_of(D, split, bool(a.smoke))
    img = torch.from_numpy(np.stack([D.image(x) for x in v])).to(dev)                 # the image tokens alone: no label comes near this step
    c = written(m, img, n, seed + (50 if a.save == "loss" else 0), rows=18 if a.smoke else MANY)
    w = written(m, img[R.derangement(len(v), 0)], rows=MANY)[:, 0]
    t1, draw = time.time(), K.Maps(dev, 2 if dev == "cpu" else 0)
    np.savez(out / "codes.npz", best=c[:, 0].cpu().numpy().astype(np.uint16), drawn=c[:, 1:].cpu().numpy().astype(np.uint16), wrong=w.cpu().numpy().astype(np.uint16), views=v)
    for j, k in enumerate(LV):
        np.save(out / f"best_L{k}.npy", draw(c[:, 0, j], k).cpu().numpy())
        np.save(out / f"wrong_L{k}.npy", draw(w[:, j], k).cpu().numpy())
        pack(out / f"drawn_L{k}.npz", np.concatenate([draw(q[:, 1:, j], k).view(len(q), n, 224, 224).cpu().numpy() for q in c.split(64)]))
    TF.put(out / "metadata.json", {"when": TF.now(), "gpu": a.expect_gpu, "run": a.run, "save": a.save, "n": len(v), "draws": n, "seconds": [round(t1 - t0), round(time.time() - t1)], "weights_sha256": d[f"{FILE[a.save]}_sha256"],
                                   "code_sha256": CODE, "views_sha256": hashlib.sha256(v.astype(np.int64).tobytes()).hexdigest(), "maps_sha256": {p.name: TF.sha(p) for p in sorted(out.glob("*_L*.np*"))}})
    print(f"{a.run}, {a.save}: {len(v)} crops, {1 + n} sequences each, in {time.time() - t0:.0f} s", flush=True)
    return 0


def cmd_apart(a) -> int:
    """O_code's 8 stored draws a cell as maps. Their vote must be the vote it was read with."""
    import torch
    gated()
    allowed("test", a.run, code_arm()["runs"])
    TF = O_CODE["swap"]()
    TF.PX.card(a.expect_gpu)
    src, out = O_CODE["out"] / "runs" / a.run / f"maps_test_{a.save}", OUT / "apart" / f"{a.run}_{a.save}"
    if (out / "metadata.json").exists():
        print("done already")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    draw, z, t0, same = K.Maps("cuda"), np.load(src / "codes.npz"), time.time(), {}
    for k in LV:
        c, old = torch.from_numpy(z[f"vote_L{k}"].astype(np.int64)).cuda(), np.load(src / f"vote_L{k}.npy", mmap_mode="r")
        x = torch.cat([draw(q, k).view(len(q), -1, 224, 224) for q in c.split(8)])    # the vote's own batches
        same[f"L{k}"] = float(np.mean([(K.majority(q[None], K.S_NCLS[k])[0].cpu().numpy() == old[i]).mean() for i, q in enumerate(x)]))
        pack(out / f"drawn_L{k}.npz", x.cpu().numpy())
        del x
    if min(same.values()) < 0.9999:
        raise SystemExit(f"the redrawn maps do not give the stored vote: {same}")
    TF.put(out / "metadata.json", {"when": TF.now(), "gpu": a.expect_gpu, "run": a.run, "save": a.save, "seconds": round(time.time() - t0), "vote_as_stored": same, "code_sha256": CODE})
    print(f"{a.run}, {a.save}: {json.dumps(same)} in {time.time() - t0:.0f} s", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------------- the counts
def draws_of(arm: str, run: str, save: str) -> list:
    """The three levels' drawn maps, (draws, 224, 224) a crop: this arm's sequences, O_code's codes named apart, or our own way's sequences."""
    if arm == "own":
        import terramind_ft_read as RD
        return [np.load(RD.MAPS5 / RD.OURS[run] / f"chain_L{k}.npy", mmap_mode="r") for k in LV]
    d = OUT / "runs" / run / f"maps_test_{save}" if arm == "seq" else OUT / "apart" / f"{run}_{save}"
    return [Packed(d / f"drawn_L{k}.npz") for k in LV]


def maps_of(arm: str, run: str, save: str, way: str):
    """crop -> its three maps under one way of reading."""
    import consistency_step6_read as R
    if way in ("best", "wrong"):
        folder, stem = {"seq": (OUT, way), "code": (O_CODE["out"], way), "lin": (S.OUT, "argmax")}[arm]
        x = [np.load(folder / "runs" / run / f"maps_test_{save}" / f"{stem}_L{k}.npy", mmap_mode="r") for k in LV]
        return lambda i: tuple(q[i] for q in x)
    q = draws_of(arm, run, save)
    if way.startswith("draw"):
        return lambda i: tuple(x[i][int(way[4:])] for x in q)
    of = lambda i: [np.asarray(x[i]) for x in q]
    return {"vote": lambda i: tuple(R.vote(x, R.NCLS[k]) for k, x in zip(LV, of(i))), "joint": lambda i: R.joint_vote(*of(i)), "path": lambda i: R.valid_path_rule(*of(i))}[way]


def beside(maps, truth, scene, n: int) -> dict:
    """Per scene: labelled pixels and pixels right at L3 in each of the map's 14 rows of cells; and the classes a crop holds on its labelled pixels, per
    level, in the map and in the truth, with the number of crops."""
    import consistency_step6_read as R
    rows, classes = np.zeros((n, 14, 2)), np.zeros((n, 3, 2))
    crops = np.bincount(scene, minlength=n).astype(float)
    for i, s in enumerate(scene):
        t, m = np.asarray(truth[i]), maps(i)
        on = t > 0
        rows[s, :, 0] += on.reshape(14, -1).sum(1)
        rows[s, :, 1] += (on & (m[2] == t)).reshape(14, -1).sum(1)
        for j, y in enumerate((R.P1[t], R.P2[t], t)):
            classes[s, j] += len(np.unique(m[j][on])), len(np.unique(y[on]))
    return {"rows": rows, "classes": classes, "crops": crops}


def of_draws(q: list, truth, scene, n: int) -> dict:
    """Per scene, over a crop's draws. keep: labelled pixels, how many of them fit their own draw's L1 map at L2 and at L3, how many another draw's (the mean
    over the others). halves: for the better and the worse half of the draws by L3, labelled pixels, wrong at L3, contradicting among those."""
    import consistency_step6_read as R
    keep, halves = np.zeros((n, 2, 3)), np.zeros((n, 2, 3))
    for i, s in enumerate(scene):
        t = np.asarray(truth[i])
        on = t > 0
        t, (a, b, c) = t[on], (np.asarray(x[i])[:, on] for x in q)
        w = len(a)
        for j, p in enumerate((R.P12[b], R.P1[c])):
            keep[s, j] += p.size, (p == a).sum(), sum((p == np.roll(a, r, 0)).sum() for r in range(1, w)) / max(w - 1, 1)
        wrong, bad = c != t, (R.P1[c] != a) | (R.P2[c] != b)
        order = np.argsort(wrong.sum(1), kind="stable")
        for j, h in enumerate((order[:w // 2], order[w // 2:])):
            halves[s, j] += len(h) * len(t), wrong[h].sum(), (wrong & bad)[h].sum()
    return {"keep": keep, "halves": halves}


def count_file(key: tuple) -> Path:
    arm, run, save, way = key
    return OUT / "counts" / f"{arm}__{run}@{save}__{way}.npz"


def crops() -> tuple:
    """Every test crop's scene, the scenes' number, the crops' L3 labels, and another crop for each."""
    import consistency_step6_read as R
    v = R.test_views()
    scene, names = R.scene_index(v, np.arange(len(v)))
    return scene, len(names), np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r"), R.derangement(len(v), 0)


def count_one(key: tuple) -> str:
    """One way of reading: the frozen reader's counts, Section 21's, and beside()'s; or a run's draws."""
    import terramind_ft_read as RD
    f = count_file(key)
    if f.exists() and str(np.load(f)["code"]) == CODE:
        return ""
    (scene, n, truth, sig), t0 = crops(), time.time()
    if key[3] == "draws":
        z = of_draws(draws_of(*key[:3]), truth, scene, n)
    else:
        m = RD.cached(maps_of(*key))
        z = RD.tally(m, truth, scene, n, sig) | {"bad": K.contradicting(m, truth, scene, n)} | beside(m, truth, scene, n)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, code=CODE, **z)
    return f"{f.stem} {time.time() - t0:.0f} s"


def keys() -> list:
    """Everything the read needs from maps, one key a way of reading."""
    out = [("own", o, "-", "vote") for o in ("ours_42", "ours_43")]
    for sv in SAVES:
        n = plan()["draws"][sv]
        d, full = [f"draw{j}" for j in range(n)], n == DRAWS
        out += [("lin", r, sv, "best") for r in lin_runs()]
        out += [("seq", r, sv, w) for r in chosen() for w in ("best", "wrong", *d, *(("vote", "joint", "draws") if full else ()))]
        out += [("code", r, sv, w) for r in code_runs() for w in ("best", *((*d, "vote", "path", "draws") if full else ()))]
    return out


def of_seeds(runs: list) -> list:
    """A run of seed 42 and one of seed 43: a third seed of another arm has no partner here."""
    return [next(r for r in runs if r.endswith(f"_s{s}")) for s in SEEDS]


code_runs = lambda: of_seeds(code_arm()["runs"])
lin_runs = lambda: of_seeds(K.linear_arm()["runs"])


def cmd_count(a) -> int:
    from multiprocessing import Pool
    todo = keys()
    with Pool(int(os.environ.get("JOBS", 1)), maxtasksperchild=1) as p:
        for x in p.imap_unordered(count_one, todo):
            if x:
                print("counted", x, flush=True)
    return 0


# --------------------------------------------------------------------------------------------------------- the words
LOW, COVER, APART_BY = 2.1, (14, 32), 15.3                                            # Section 21's control: its largest shift, the arms' shares of wrong pixels, their distance
TWO, SEEN = " (two seeds, not confirmed by a third)", " (two seeds)"
SIDE = {"three linear layers": ("On MM-5B, ", "when three linear layers name the classes, with the same training", "three linear layers with the same training"),
        "three UPerNet decoders": ("On MM-5B, ", "when three UPerNet decoders name the classes, with the same training", "three UPerNet decoders with the same training"),
        "codes named apart": ("With the same codes and the same training, ", "when it names each code on its own", "naming each code on its own")}
SHORT = {"three linear layers": "the linear layers", "three UPerNet decoders": "the UPerNet decoders", "codes named apart": "codes named apart"}
CLAUSE = {"fewer": "it contradicts itself less", "more": "it contradicts itself more", "ruled out": f"an advantage of more than {LOW} points is ruled out",
          "open": f"no advantage was found, and one of more than {LOW} points is not ruled out"}
CHANCE = ". Levels drawn apart contradict each other by chance alone, so this does not show that writing one after another helps"
WITH = {"best": "with its most probable codes", "draw": "with drawn codes", "vote": "for the vote of 8 sequences"}
#: the measure is a share of the pixels whose L3 is wrong, so every sentence on it says so: a less accurate side can have the smaller share and still more contradictions in all
_W, _L = "the levels agree more when they are written one after another than when each code is named on its own", "one sequence contradicts itself less than three linear layers"
TOGETHER = {(True, True): f"Where L3 is wrong, both ways of reading show that {_W}, and that {_L}{TWO}", (True, False): f"Where L3 is wrong, both ways of reading show that {_W}{TWO}, but they do not both show that {_L}",
            (False, True): f"Where L3 is wrong, both ways of reading show that {_L}{TWO}, but they do not both show that this comes from writing one after another",
            (False, False): f"Where L3 is wrong, the two ways of reading do not both show that {_W}, nor that {_L}"}
HEADS = f"Where L3 is wrong, one sequence contradicts itself less than three ordinary heads, linear layers or UPerNet decoders, in both ways of reading{TWO}"
KEEPS = {"yes": "The finer levels of its sequences follow the coarse map they wrote", "no": "The finer levels of its sequences do not follow the coarse map they wrote", "in part": "The finer levels of its sequences follow the coarse map they wrote only in part"}
#: behind "ruled out" and "open"; and behind "fewer". "": not measured at this save, or not usable
THEN = {"yes": ", although its finer levels follow the coarse map it wrote", "no": ". But its finer levels do not follow the coarse map it wrote, so this training did not bring that into use",
        "in part": ", although its finer levels follow the coarse map it wrote in part", "broken": "", "": ""}
UNREAD = ". But its finer levels hardly follow the L1 map it wrote (at most 0.1, where 1 is always), so it is not shown that its lead comes from reading that map"
COST = {"higher": "Under this recipe, our decoder scores higher at L3 when it names each map code on its own than when it writes them one after another",
        "lower": "Under this recipe, our decoder scores higher at L3 when it writes its map codes one after another than when it names each on its own",
        "within the bar": "Under this recipe, writing the map codes one after another instead of naming each on its own changes our decoder's L3 score by less than 3 points",
        "not found": "Under this recipe, we did not find a difference at L3 between naming each map code on its own and writing them one after another, and one of 3 points or more is not ruled out"}
GIVEN = {"higher": "Under this recipe, our decoder scores higher at L3 when three linear layers name classes than when it writes map codes one after another",
         "lower": "Under this recipe, our decoder scores higher at L3 when it writes map codes one after another than when three linear layers name classes",
         "within the bar": "Under this recipe, writing map codes one after another instead of letting three linear layers name classes changes our decoder's L3 score by less than 3 points",
         "not found": "Under this recipe, we did not find a difference at L3 between three linear layers that name classes and map codes written one after another, and one of 3 points or more is not ruled out"}
OWN = {"higher": "Trained like the heads, our decoder's sequences score higher at L3 than those of our own way", "lower": "Trained like the heads, our decoder's sequences score lower at L3 than those of our own way",
       "within the bar": "Trained like the heads, our decoder's sequences score within 3 points of our own way's at L3",
       "not found": "We did not find a difference at L3 between our decoder's sequences trained like the heads and those of our own way, and one of 3 points or more is not ruled out"}
RATED, UNFIT = "Every sentence here holds at the rate of the other arms, not searched for it", "Every sentence here holds at a rate that was not searched for it and may not suit it"
CROSS = "our own way ran on A100s and also learned other orders, so the difference includes those too"


def word(c: dict) -> str:
    """One sequence minus the other side, in contradictions where L3 is wrong."""
    lo, hi = c["ci"]
    if c["over_gaps"] and (hi < 0 or lo > 0):
        return "fewer" if hi < 0 else "more"
    return "ruled out" if lo > -LOW and c["largest_seed_gap"] < LOW else "open"


def against(side: str, w: dict) -> str:
    """w: "best" and "draw" -> word()."""
    lead, when, than = SIDE[side]
    b, d = w["best"], w["draw"]
    if b != d:
        t = f"{lead}where L3 is wrong, one sequence against {than}: {WITH['best']} {CLAUSE[b]}; {WITH['draw']} {CLAUSE[d]}" + (TWO if {b, d} & {"fewer", "more"} else SEEN)
        return t + (CHANCE if side == "codes named apart" and d == "fewer" else "")
    if b in ("fewer", "more"):
        return f"{lead}our decoder contradicts itself {'less' if b == 'fewer' else 'more'} where it gets L3 wrong when it writes its three levels in one sequence, coarse to fine, than {when}{TWO}"
    if b == "ruled out":
        return f"{lead}writing the three levels in one sequence does not make our decoder contradict itself less by more than {LOW} points where it gets L3 wrong, against {than}{SEEN}"
    return f"{lead}we did not find that writing the three levels in one sequence makes our decoder contradict itself less where it gets L3 wrong than {than}, and an advantage of more than {LOW} points is not ruled out"


def voted(w: dict, v: str, side: str = "the linear layers") -> str:
    """The vote's word behind one pass's two."""
    if v in ("ruled out", "open"):
        return f"Where L3 is wrong, a vote of 8 sequences against {side}: {CLAUSE[v]}" + (SEEN if v == "ruled out" else "")
    t = f"a vote of 8 sequences contradicts itself {'less' if v == 'fewer' else 'more'} than {side}{TWO}"
    if v == "fewer" and w["best"] == w["draw"] and w["best"] in ("ruled out", "more"):
        return "Where L3 is wrong, one pass gives no advantage" + (f" of more than {LOW} points" if w["best"] == "ruled out" else "") + f"; {t}"
    return f"Where L3 is wrong, {t}"


def accuracy(c: dict, seq: float, other: float) -> str:
    """What accuracy may have to do with one difference: "outside" what the control covers, within its "shift", or nothing to say. seq, other: % of the
    labelled pixels with a level wrong."""
    import terramind_ft_among_wrong as AW
    lo, hi = sorted((seq, other))
    if round(lo) < COVER[0] or round(hi) > COVER[1] or hi - lo > APART_BY:
        return "outside"
    return "shift" if AW.noted(c, (seq, other)) else ""


def asides(C: dict, wrong: dict, pairs: list) -> tuple:
    """accuracy() of each (side, way) of `pairs` in words, and its kinds alone. wrong: ("seq" or the side, way) -> % of the labelled pixels with a level wrong."""
    kind = {(s, k): accuracy(C[s][k], wrong["seq", k], wrong[s, k]) for s, k in pairs}
    sides, out, near = list(dict.fromkeys(s for s, _ in pairs)), [q for q, v in kind.items() if v == "outside"], [q for q, v in kind.items() if v == "shift"]
    span = lambda v: "{}%".format(" to ".join(dict.fromkeys(f"{x:.0f}" for x in (min(v), max(v)))))
    t = ""
    if out:
        ways = list(dict.fromkeys(k for _, k in out))
        mine = "The vote has" if ways == ["vote"] else "One sequence has"
        have = " and ".join(f"{wrong['seq', k]:.0f}%{' of the pixels' if k == ways[0] else ''} {WITH[k]}" for k in ways) if len(sides) == 1 and ways != ["vote"] else f"{span([wrong['seq', k] for k in ways])} of the pixels"
        t = f". {mine} a level wrong in {have}, against " + " and ".join(f"{span([wrong[s, k] for q, k in out if q == s])} for {SHORT[s]}" for s in sides if any(q == s for q, _ in out)) + "; our control does not cover that, and accuracy may have helped or hurt it"
    if near:
        same = "no larger than the shift between arms of one design that differ only in accuracy"
        if len(sides) > 1:
            t += f". The difference from {' and from '.join(SHORT[s] for s in sides if any(q == s for q, _ in near))} is, in at least one way of reading, {same}"
        else:
            t += f". {'In both ways of reading' if len(near) == 2 else WITH[near[0][1]][0].upper() + WITH[near[0][1]][1:]}, the difference is {same}"
    return t, tuple(kind.values())


def keeps(own: dict, control: dict) -> str:
    """level -> the two seeds' values, for this arm and for codes named apart."""
    if max(abs(x) for q in control.values() for x in q) > 0.1:
        return "broken"
    v = [x for q in own.values() for x in q]
    return "yes" if min(v) >= 0.5 else "no" if max(v) <= 0.1 else "in part"


def one_save(C: dict, wrong: dict, right: dict, kept: str) -> dict:
    """One save's sentences: name -> (the words, what stands behind them, the kinds of remark on accuracy in it, whether the best-scoring save writes it).
    C: side -> way -> the difference in contradictions, one sequence (or the vote of 8) minus the side; wrong: % of the labelled pixels with a level wrong;
    right: % with all three levels right; kept: keeps() where it was measured, else ""."""
    w = {s: {k: word(c) for k, c in q.items()} for s, q in C.items()}
    lin, apart, one = w["three linear layers"], w["codes named apart"], ("best", "draw")
    apart = apart if "draw" in apart else {}                                          # its draws are not drawn as maps where the hours cut them
    fewer = lambda q: [q.get(k) == "fewer" for k in one]

    def put(words: str, sides: list, ways: tuple = one, clause: str = "", write: bool = True) -> tuple:
        note, kinds = asides(C, wrong, [(s, k) for s in sides for k in ways])
        return words, clause + note, kinds, write
    unread = lambda *q: UNREAD if kept == "no" and any(any(fewer(x)) for x in q) else ""
    L_, U_, A_ = "three linear layers", "three UPerNet decoders", "codes named apart"
    out = {"one pass against classes": put(against(L_, lin), [L_], clause=THEN[kept] if {lin[k] for k in one} <= {"ruled out", "open"} else unread(lin))}
    if "vote" in lin:
        out["the vote against classes"] = put(voted(lin, lin["vote"]), [L_], ("vote",), write=not all(fewer(lin)))
        out["the free way"] = ("By the best path of the tree, three linear layers reach no contradiction at all in one pass", f", with all three levels right in {right['lin path']:.1f}% of the pixels, against {right['vote']:.1f}% for the vote of 8 sequences", (), True)
    out["one pass against UPerNet decoders"] = put(against(U_, w[U_]), [U_])
    if all(fewer(lin) + fewer(w[U_])):
        out["both kinds of heads"] = put(HEADS, [L_, U_], clause=unread(lin))
    if apart:
        out["one pass against codes named apart"] = put(against(A_, apart), [A_], clause=unread(apart))
        out["the vote against codes named apart"] = put(voted({"best": "", "draw": "-"}, apart["vote"], "a vote over codes named apart") + ". By the best path of the tree through the same 8 draws, codes named apart have no contradiction at all", [A_], ("vote",),
                                                        f", with all three levels right in {right['code path']:.1f}% of the pixels, against {right['vote']:.1f}% for the vote of 8 sequences")
        both = all(fewer(apart)), all(fewer(lin))
        out["both together"] = put(TOGETHER[both], [A_, L_], clause=unread(*[q for q, x in zip((apart, lin), both) if x]))
    return out


def two_saves(score: dict, loss: dict, full: bool) -> dict:
    """What is written: name -> (the best-scoring save's sentence, what the lowest-loss save says where that is not the same, or None). full: whether every
    map was drawn at the lowest-loss save too."""
    out = {}
    for k, (words, behind, kinds, write) in score.items():
        if not write:
            continue
        if k not in loss:
            second = "this is not shown" if full or k == "both kinds of heads" else "no vote was drawn there" if k == "the free way" else "no such maps were drawn"
        elif loss[k][0] != words:
            second = "".join(loss[k][:2])
        else:
            second = None if loss[k][2] == kinds else "the same" + (loss[k][1] or ", and there no remark on accuracy is needed")
        out[k] = (words + behind, second)
    return out


def scores_say(m: dict, RD) -> tuple:
    """L3's scores: m[arm] -> terramind_ft_read.mean's. Every vote here lets each level vote for itself, so that the parts add up."""
    c = {"codes apart minus one after another": {"vote": ("code vote", "vote"), "best": ("code best", "best")}, "classes minus one after another": {"vote": ("lin", "vote"), "best": ("lin", "best")},
         "one after another minus our own way": {"vote": ("vote", "own")}, "classes minus codes apart": {"vote": ("lin", "code vote")}, "classes minus our own way": {"vote": ("lin", "own")}}
    D = {n: {k: {q: RD.compare(m[x], m[y], q) for q in S.KEYS} for k, (x, y) in p.items() if x in m and y in m} for n, p in c.items()}
    say, t = lambda T, n: {k: S.say(T, x["miou3"]) for k, x in D[n].items()}, {}
    for n, name, T in (("what writing one after another costs", "codes apart minus one after another", COST), ("what a user gives up", "classes minus one after another", GIVEN)):
        s = say(T, name)
        t[n] = K.either(s["vote"], s["best"]) if "vote" in s else f"{s['best']} (each cell's best code)"
    if "vote" in D["one after another minus our own way"]:
        t["against our own way"] = say(OWN, "one after another minus our own way")["vote"]
        p = [D[n]["vote"]["miou3"]["difference"] for n in ("classes minus our own way", "classes minus codes apart", "codes apart minus one after another", "one after another minus our own way")]
        whole = "" if S.size(D["classes minus our own way"]["vote"]["miou3"]) == "higher" else "The linear layers' lead over our own way does not clear the bar here, so the parts have no whole to explain. "
        t["the parts"] = whole + "Of {:+.1f} points at L3 by which three linear layers lead our own way, written coarse to fine, {:+.1f} go with the codes, {:+.1f} with writing them one after another and {:+.1f} with the training".format(*p)
    return D, t


# ---------------------------------------------------------------------------------------------------------- the read
def cmd_read(a) -> int:
    gated()
    import terramind_ft as TF
    import terramind_ft_among_wrong as AW
    import terramind_ft_read as RD
    runs, codes, lin, W = chosen(), code_runs(), lin_runs(), RD.R.boot_weights(RD.SCENES)
    done = {n: json.loads((f / "runs" / n / "done.json").read_text()) for f, ns in ((OUT, runs), (O_CODE["out"], codes), (S.OUT, lin)) for n in ns}
    seen = {s: done[n]["views"] for s, n in zip(SEEDS, lin)}
    bad = [n for n, d in done.items() if d["views"] != seen[d["cfg"]["seed"]] or "TITAN V" not in d["gpu"]] + [n for n in runs if done[n]["cfg"]["added_by"] != CODE or done[n]["loop"] != O_CODE["code"]]
    if bad or seen[42] == seen[43]:
        raise SystemExit(f"the read is invalid: other crops, another card or another version: {bad}")

    @functools.lru_cache(None)
    def z(*key) -> dict:
        x = dict(np.load(count_file(key)))
        if str(x.pop("code")) != CODE:
            raise SystemExit(f"{key}: counted by another version")
        return x

    def frozen(folder: Path, who: str, way: str) -> dict:
        RD.COUNTS = folder / "counts"
        return RD.stats(RD.load(who, way), W)
    over = lambda xs: {k: (float(np.mean([x[k][0] for x in xs])), np.mean([x[k][1] for x in xs], 0)) for k in xs[0]}
    share = lambda xs, i, j: over([{"x": (100 * x[:, i].sum() / x[:, j].sum(), 100 * (W @ x[:, i]) / (W @ x[:, j]))} for x in xs])
    zl, zo = (dict(np.load(f)) for f in (S.OUT / "among_wrong" / "among_wrong.npz", S.BASE / "same" / "among_wrong.npz"))
    upper = zo["o"].tolist()
    if str(zl["code"]) != AW.CODE or str(zo["code"]) != AW.CODE or zl["o"].tolist() != lin or [r[-2:] for r in upper] != ["42", "43"]:
        raise SystemExit("the read is invalid: the heads' contradictions were counted by another version or for other runs")
    own = {"own draw": lambda s: [zl[f"sample{j}|-|{s}"] for j in range(DRAWS)], "own joint": lambda s: [zl[f"vote|-|{s}"]]}
    res = {}
    for sv in SAVES:
        n = plan()["draws"][sv]
        full = n == DRAWS
        ways = {"best": ("seq", ["best"]), "draw": ("seq", [f"draw{j}" for j in range(n)]), "wrong": ("seq", ["wrong"]), "code best": ("code", ["best"])}
        if full:
            ways |= {"vote": ("seq", ["vote"]), "joint": ("seq", ["joint"]), "code vote": ("code", ["vote"]), "code path": ("code", ["path"]), "code draw": ("code", [f"draw{j}" for j in range(n)])}
        z_of = {w: {s: [z(arm, r, sv, x) for x in xs] for s, r in zip(SEEDS, runs if arm == "seq" else codes)} for w, (arm, xs) in ways.items()}
        m = {w: RD.mean([over([RD.stats(x, W) for x in q[s]]) for s in SEEDS]) for w, q in z_of.items()}
        m |= {"lin": RD.mean([frozen(S.OUT, f"{r}@{sv}", "alone") for r in lin]), "lin path": RD.mean([frozen(S.OUT, f"{r}@{sv}", "path") for r in lin]),
              "upernet": RD.mean([frozen(S.BASE / "same", f"{r}@{sv}", "alone") for r in upper]), "own": RD.mean([RD.stats(z("own", o, "-", "vote"), W) for o in RD.OURS]),
              "own joint": RD.mean([frozen(S.BASE, o, "sequence") for o in RD.OURS]), "own draw": RD.mean([over([frozen(S.BASE, o, f"one_chain_{j}") for j in range(DRAWS)]) for o in RD.OURS])}
        off = {r: x / max(y, 1e-9) for r, x, y in zip(runs, m["wrong"]["miou3"]["seeds"], m["best"]["miou3"]["seeds"])}
        if max(off.values()) >= 0.5:
            raise SystemExit(f"the read is invalid: another crop's image reads too well: {off}")
        b = {w: {s: [x["bad"] for x in q[s]] for s in SEEDS} for w, q in z_of.items()}
        b |= {"own": {s: [z("own", o, "-", "vote")["bad"]] for s, o in zip(SEEDS, RD.OURS)}, "lin": {s: [zl[f"O|{sv}|{s}"]] for s in SEEDS}, "upernet": {s: [zo[f"O|{sv}|{s}"]] for s in SEEDS}} | {w: {s: f(s) for s in SEEDS} for w, f in own.items()}
        if full and any(x[:, 3].sum() for s in SEEDS for x in b["code path"][s]):
            raise SystemExit("the read is invalid: the best path of the tree contradicts itself")
        con = {w: RD.mean([share(q[s], 3, 2) for s in SEEDS]) for w, q in b.items()}
        lab = z("own", "ours_42", "-", "vote")["lab"].sum()
        part = {w: [float(np.mean([100 * x[:, i].sum() / lab for s in SEEDS for x in q[s]])) for i in (0, 2)] for w, q in b.items()}
        pairs = {"three linear layers": {"best": ("best", "lin"), "draw": ("draw", "lin"), "vote": ("joint", "lin")}, "three UPerNet decoders": {"best": ("best", "upernet"), "draw": ("draw", "upernet")},
                 "codes named apart": {"best": ("best", "code best"), "draw": ("draw", "code draw"), "vote": ("joint", "code vote")}}
        there = {side: {w: xy for w, xy in q.items() if set(xy) <= set(con)} for side, q in pairs.items()}
        C = {side: {w: RD.compare(con[x], con[y], "x") for w, (x, y) in q.items()} for side, q in there.items()}
        wrong = {("seq", w): part[x][0] for w, x in (("best", "best"), ("draw", "draw"), ("vote", "joint")) if x in part} | {(side, w): part[y][0] for side, q in there.items() for w, (_, y) in q.items()}
        right = {k: m[x]["right"]["point"] for k, x in (("lin path", "lin path"), ("vote", "joint"), ("code path", "code path")) if x in m}
        res[sv] = {"C": C, "wrong": wrong, "right": right, "m": m, "con": con, "part": part, "z": z_of, "another_crop_share": off, "full": full}
    follow_, halves = {}, {}
    for arm, rs in (("seq", runs), ("code", codes)):
        q = [z(arm, r, "score", "draws") for r in rs]
        follow_[arm] = {f"L{k}": [float((x["keep"][:, j, 1].sum() - x["keep"][:, j, 2].sum()) / (x["keep"][:, j, 0].sum() - x["keep"][:, j, 2].sum())) for x in q] for j, k in enumerate((2, 3))}
        h = [RD.mean([share([x["halves"][:, j]], 2, 1) for x in q]) for j in (0, 1)]
        halves[arm] = {"worse minus better": RD.compare(h[1], h[0], "x"), "L3 wrong, %, better and worse half": [float(np.mean([100 * x["halves"][:, j, 1].sum() / x["halves"][:, j, 0].sum() for x in q])) for j in (0, 1)]}
    kept = keeps(follow_["seq"], follow_["code"])
    foreign = {r: json.loads((OUT / "foreign" / f"{r}.json").read_text()) for r in runs}
    level = lambda d: d["miou"][str(d["top"])]
    behind = [float(np.mean([f(level(done[c])) - f(foreign[r]["selection"]) for r, c in zip(runs, codes)])) for f in (lambda q: float(np.mean(list(q.values()))), lambda q: q["L3"])]
    rate = UNFIT if behind[0] > S.MARGIN or behind[1] > S.BAR else RATED
    sc = {sv: scores_say(r["m"], RD) for sv, r in res.items()}
    words = two_saves(*[one_save(r["C"], r["wrong"], r["right"], kept if sv == "score" else "") for sv, r in res.items()], res["loss"]["full"])
    lv = lambda q: ", ".join(f"{k} {x[0]:.2f} and {x[1]:.2f}" for k, x in q.items())
    words["its own coarse map"] = ({**KEEPS, "broken": "The measure does not read 0 on codes named apart, so it is not used"}[kept] + f" (1 if always, 0 if never: {lv(follow_['seq'])}; codes named apart {lv(follow_['code'])})", None)
    x, y = sc["score"][1], sc["loss"][1]
    tail = {k: f" ({CROSS})" if k in ("against our own way", "the parts") else "" for k in x}
    words |= two_saves({k: (v, tail[k], (), True) for k, v in x.items()}, {k: (v, tail[k], ()) for k, v in y.items()}, res["loss"]["full"])
    title = {"best": "O_seq, best codes", "draw": "O_seq, one drawn sequence", "joint": "O_seq, joint vote of 8", "vote": "O_seq, vote of 8, each level for itself", "code best": "O_code, best codes", "code draw": "O_code, one draw of each code",
             "code vote": "O_code, vote of 8, each level for itself", "code path": "O_code, best path through the 8 draws", "lin": "O_lin, classes", "lin path": "O_lin, best path of the tree", "upernet": "O, three UPerNet decoders",
             "own draw": "S, coarse to fine, one sequence", "own joint": "S, coarse to fine, joint vote of 8", "own": "S, coarse to fine, vote of 8, each level for itself"}
    held = {}
    for sv, r in res.items():
        q = r["z"]
        c = lambda w, i: [float(np.mean([x["classes"][:, j, i].sum() / x["crops"].sum() for s in SEEDS for x in q[w][s]])) for j in range(3)]
        lc = [z("lin", n, sv, "best") for n in lin]
        held[sv] = {"truth": c("best", 1)} | {title[w]: c(w, 0) for w in ("best", "draw", "code best")} | {title["lin"]: [float(np.mean([x["classes"][:, j, 0].sum() / x["crops"].sum() for x in lc])) for j in range(3)]}
        if r["full"]:
            row = lambda w, f: RD.mean([{"x": (100 * f(x["rows"].sum(0)), np.array([100 * f(y) for y in np.einsum("bs,srk->brk", W[:2000], x["rows"])]))} for s in SEEDS for x in q[w][s]])
            first, last = (lambda y: y[0, 1] / y[0, 0]), (lambda y: y[13, 1] / y[13, 0] - y[0, 1] / y[0, 0])
            r["along"] = {n: {k: RD.compare(row(x, f), row(y, f), "x") for k, f in (("first row", first), ("last row minus first row", last))} for n, x, y in (("vote of 8", "code vote", "vote"), ("best codes", "code best", "best"))}
    P, off_ = L.points, lambda x: f"{abs(x):.1f} points {'below' if x >= 0 else 'above'}"
    name = lambda s: "best-scoring save" if s == "score" else "lowest-loss save"
    md = [f"# The same map codes one after another, trained like the heads ({TF.now()}; MM-5B's 3,389 test crops, a further look at them)", "", f"{rate}. Each sentence is the best-scoring save's; where the lowest-loss save does not say the same, that stands below it.", ""]
    md += [t for k, (x, y) in words.items() for t in [f"- **{k}:** {x}."] + ([f"    - *lowest-loss save:* {y}."] if y else [])]
    md += ["", "Contradictions where L3 is wrong, one sequence (or its vote of 8) minus the other side, points:", ""]
    md += [f"- *{side}, {w}, {name(sv)}:* {c['terramind']:.1f} against {c['ours']:.1f}, {P(c)}, largest seed gap {c['largest_seed_gap']:.1f}: {word(c)}" for side in SIDE for sv in SAVES for w, c in res[sv]["C"][side].items()]
    md += ["", "L3 mIoU, points:", ""] + [f"- *{k}, {w}, {name(sv)}:* {P(x['miou3'])}, largest seed gap {x['miou3']['largest_seed_gap']:.1f}" for sv in SAVES for k, q in sc[sv][0].items() for w, x in q.items()]
    md += ["", "Beside it, deciding nothing:", ""]
    for arm, who in (("seq", "O_seq"), ("code", "O_code")):
        h = halves[arm]
        md += [f"- *the worse half of a crop's 8 draws minus the better half, {who}:* {P(h['worse minus better'])} in contradictions, with L3 wrong in {h['L3 wrong, %, better and worse half'][1]:.0f} against {h['L3 wrong, %, better and worse half'][0]:.0f}% of the pixels"]
    md += [f"- *behind another crop's L1 map, selection crops, {r}:* " + "; ".join(f"{k} follows it {x[k]['follow']:.2f} (fits it in {100 * x[k]['A']:.0f}%, its own in {100 * x[k]['B']:.0f}%, by chance {100 * x[k]['C']:.0f}%)" for k in ("L2", "L3")) for r, x in foreign.items()]
    md += [f"- *classes a crop (L1, L2, L3), {name(sv)}:* " + "; ".join(f"{k} {' / '.join(f'{x:.1f}' for x in v)}" for k, v in held[sv].items()) for sv in SAVES]
    md += [f"- *pixels right at L3, O_code minus O_seq, {w}, {k}, {name(sv)}:* {P(c)}, largest seed gap {c['largest_seed_gap']:.1f}" for sv in SAVES for w, q in res[sv].get("along", {}).items() for k, c in q.items()]
    md += [f"- *rate:* {chosen()[0].split('_lr')[1].split('_s')[0]}, O_code's; on the selection crops the best codes read {off_(behind[0])} O_code's in the mean over the levels and {off_(behind[1])} it at L3", f"- *hours:* {json.dumps(plan())}", S.HEAD_TEST]
    cell = lambda q, f: " / ".join(f"{x:.{f}f}" for x in q["seeds"])
    for sv, r in res.items():
        md += ["", f"## {name(sv).capitalize()}, seed by seed", "", "| | L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % | contradicting where L3 is wrong, % | L3 wrong, % | a level wrong, % |", "|---" * 10 + "|"]
        md += [f"| {t} | " + " | ".join(cell(r["m"][w][k], 3 if k == "agree" else 1) for k in S.KEYS) + " | " + (f"{cell(r['con'][w]['x'], 1)} | {r['part'][w][1]:.1f} | {r['part'][w][0]:.1f}" if w in r["con"] else "0 (by construction) | - | -" if w == "lin path" else "- | - | -") + " |" for w, t in title.items() if w in r["m"]]
    keep = ("C", "right", "another_crop_share", "along")
    TF.put(OUT / "read.json", {"when": TF.now(), "code_sha256": CODE, "runs": {"seq": runs, "codes": codes, "lin": lin, "upernet": upper}, "rate": rate, "words": {k: dict(zip(("best-scoring save", "lowest-loss save"), x)) for k, x in words.items()}, "follow": follow_, "keeps": kept, "halves": halves, "foreign": foreign, "classes": held, "below_codes_on_selection": behind, "plan": plan(),
                               "saves": {sv: {k: r[k] for k in keep if k in r} | {"wrong": {f"{x} | {y}": v for (x, y), v in r["wrong"].items()}, "a level wrong and L3 wrong, %": r["part"], "scores": {n: {k: {x: c[x] for x in S.KEYS} for k, c in q.items()} for n, q in sc[sv][0].items()},
                                              "seeds": {w: {k: r["m"][w][k]["seeds"] for k in S.KEYS} | ({"contradicting": r["con"][w]["x"]["seeds"]} if w in r["con"] else {}) for w in r["m"]}} for sv, r in res.items()}})
    (OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# ----------------------------------------------------------------------------------------------------- the card's check
def seconds(step: float, loss_pass: float, one: float, many: float, maps: float, start: float, draws_loss: int = DRAWS, selection_step: int = 1) -> dict:
    """What each of a seed's steps takes, from measured speeds: seconds a step and a loss pass over the selection crops, sequences a second (the best one
    alone; 9 a crop), maps a second, seconds that a writing takes beside its batches. 100 s to start each. What the card's stops cost is not in it."""
    n, t = 1788 / selection_step, 3389
    w, d = n / one, 3 * n / maps
    out = {"train": 25 * (316 * step + loss_pass + w + d + start) + 2 * (loss_pass + 2 * (w + start) + 3 * d),       # at the end both saves again, and with another crop's image
           "foreign": 1788 * (5 / 3) / one + 5 * 1788 / maps + 2 * start}
    for s, q in (("score", DRAWS), ("loss", draws_loss)):
        out[f"predict {s}"] = t * (1 + q) / many + t / one + 3 * t * (2 + q) / maps + 2 * start
        if q == DRAWS:                                                                # O_code's draws, at the saves where all 8 are drawn here
            out[f"apart {s}"] = 3 * t * DRAWS / maps
    return {k: v + 100 for k, v in out.items()}


def hours(*a) -> float:
    return len(SEEDS) * sum(seconds(*a).values()) / 3600


def cuts(*speeds) -> dict:
    """The rule's cuts, in its order: fewer draws at the lowest-loss save as soon as the arm takes more than 8 hours, every second selection crop only above 10. Never a seed."""
    for name, d, s, most in (("nothing", DRAWS, 1, UNCUT), ("2 draws at the lowest-loss save, and no codes named apart there", 2, 1, LIMIT), ("the same, and half of the selection crops", 2, 2, LIMIT)):
        h = hours(*speeds, d, s)
        if h <= most:
            return {"cut": name, "hours": round(h, 2), "draws": {"score": DRAWS, "loss": d}, "selection_step": s, "fits": True, "minutes": {k: math.ceil(v / 60) for k, v in seconds(*speeds, d, s).items()}}
    return {"cut": name, "hours": round(h, 2), "fits": False}


def beside_pass(m, x, codes, levels=LV) -> dict:
    """Codes written one after another, (B, 3, 196), held against one complete pass behind them, as in training: where does the pass name another code, and how close are the two there?"""
    import torch
    other, off, gap = 0, [], []
    for i in range(0, len(x), 32):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            s = scores(m, forward(m, torch.cat([x[i:i + 32, :1], codes[i:i + 32].reshape(-1, 3, 14, 14)], 1)))
        for k in levels:
            q, c = s[k].float(), codes[i:i + 32, k - 1][:, None]
            best, at = q.max(1, keepdim=True)                                         # no topk on this card: over a large vocabulary it has hung it
            other += int((at != c).sum())
            off.append((best - q.gather(1, c)).flatten())
            gap.append((best[:, 0] - q.scatter(1, at, -math.inf).amax(1)).flatten())
    off = torch.cat(off)
    return {"cells": off.numel(), "the pass names another code, %": 100 * other / off.numel(), "further than NEAR behind its best, %": 100 * float((off > NEAR).sum()) / off.numel(), "furthest, nats": float(off.max()),
            "from the best code to the next, median, nats": float(torch.cat(gap).cpu().median())}


def holds(r: dict) -> bool:
    return r["the pass names another code, %"] <= OTHER and r["further than NEAR behind its best, %"] <= FAR


def surprise(m, x, codes) -> dict:
    """By how many nats a cell are sequences (B, 3, 196) less probable than draws are on average, and how many standard errors is that? About 0 for draws from the pass's own
    probabilities, whatever the histories (the cells' differences are not correlated), and far below 0 for the most probable sequence."""
    import torch
    d = []
    for i in range(0, len(x), 32):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            s = scores(m, forward(m, torch.cat([x[i:i + 32, :1], codes[i:i + 32].reshape(-1, 3, 14, 14)], 1)))
        for k in LV:
            p = s[k].float().log_softmax(1)
            d.append((-p.gather(1, codes[i:i + 32, k - 1][:, None])[:, 0] + (p.exp() * p).sum(1)).flatten())
    d = torch.cat(d)
    return {"nats a cell": float(d.mean()), "standard errors": float(d.mean() / d.std() * len(d) ** 0.5), "cells": len(d)}


def trained(TF):
    """O_code's own trained network, seed 42 at its best-scoring save, in this arm's place. Its layers name the same codes, and its codes depend on the crop, which those of a network at
    its start hardly do. The rows it never trained are the base's."""
    import torch
    r = O_CODE["out"] / "runs" / O_CODE["chosen"]()[0]
    d, m, key = json.loads((r / "done.json").read_text()), network(TF, 42), "encoder.embed_tokens.weight"
    if TF.sha(r / d["top_file"]) != d["top_sha256"]:
        raise SystemExit("O_code's save is not the one its run wrote")
    w, table = torch.load(r / d["top_file"], map_location="cpu", weights_only=True), m.state_dict()[key].clone()
    if CUT:
        w = {k: q for k, q in w.items() if k in m.state_dict()}
    table[:len(w[key])] = w[key]
    m.load_state_dict(w | {key: table})
    return m


def cmd_cost(a) -> int:
    """The arm's first step on the card; if it fails, the arm waits. 20 steps on training crops; half against full precision; sequences written a second; the same ones once more with a
    stop planted in the middle, which must give the same codes; then, on O_code's trained network, every shape the arm asks of the card: the most probable sequences held against one
    complete pass (control: the next crop's), the drawn ones against its probabilities (control: the most probable ones); maps a second. Nothing is scored. Writes the cuts.
    Nothing here waits for the card at every token: on 27 December it hung most often where something did."""
    import shutil
    import torch
    shutil.rmtree(OUT / "writing" / TAG[0], ignore_errors=True)                       # an earlier attempt's batches would be found, not written
    TF, small_ = swap(), a.smoke == "cpu"                                             # small_: Q13, the same lines on the processor with a few crops and three layers
    dev, n, bs, rows, more = ("cpu", 2, 2, 2, 9) if small_ else ("cuda", 20, 32, ROWS, MANY)
    gpu = "cpu" if small_ else TF.PX.card(a.expect_gpu)
    D, C, m = TF.Data("tokens"), stored(TF.PX.TOK), network(TF, 42).to(dev).train()
    v = np.sort(D.v.view[D.v.split == "train"].to_numpy())[::97][:max(n * bs, 2 * rows, more)]
    opt, sc, t, loss, skipped = torch.optim.AdamW(m.parameters(), lr=2e-5, weight_decay=TF.WD), torch.amp.GradScaler("cuda", enabled=not small_), [], [], 0
    clock = lambda: (small_ or torch.cuda.synchronize(), time.time())[1]
    half = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=not small_)
    say = lambda **kw: print(json.dumps(kw), flush=True)
    for i, (x, y) in enumerate(D.batches(v[:n * bs], bs=bs)):
        t0 = clock()
        x, w = x.to(dev), K.labelled(y.to(dev))
        with half():
            o = scores(m, forward(m, x))
        q = sum(K.code_loss(o, {k: torch.from_numpy(C(v[i * bs:(i + 1) * bs], k)).to(dev) for k in LV}, w).values()) / (3 * w.sum())
        opt.zero_grad(set_to_none=True)
        sc.scale(q).backward()
        sc.unscale_(opt)
        skipped += not math.isfinite(float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)))
        sc.step(opt), sc.update()
        loss.append(float(q.detach()))
        t.append(clock() - t0)
    peak, step = 0.0 if small_ else torch.cuda.max_memory_reserved() / 2 ** 30, float(np.median(t[n // 4:]))
    say(seconds_a_step=step, steps_skipped=skipped, peak_GB=peak)
    m.eval()
    x = torch.cat([b for b, _ in D.batches(v[:max(2 * rows, more)], bs=bs)]).to(dev)
    err = lambda p, q: float((p.float() - q.float()).norm() / p.float().norm())
    with torch.no_grad():
        full = {k: h.clone() for k, h in forward(m, x[:bs]).items()}
        with half():
            e = max(err(full[k], h) for k, h in forward(m, x[:bs]).items())
            t0, crops = clock(), min(8 * bs, len(x))
            for i in range(0, crops, bs):
                scores(m, forward(m, x[i:min(i + bs, crops)]))
            loss_pass = (clock() - t0) * 1788 / crops
    del full, o, q
    torch.cuda.empty_cache()
    first, how = writers(m, x[:2 * rows, 0], rows=rows)                               # beside the optimizer, as after an epoch
    one = 2 * rows / how["seconds_in_batches"]
    say(sequences_a_second=one, how=how, half_against_full_precision=e, seconds_a_loss_pass=loss_pass)
    again, stopped = writers(m, x[:2 * rows, 0], rows=rows, plant=rows, quiet=60 if small_ else 0)
    stopped |= {"codes": first.numel(), "that differ": int((again != first).sum())}
    say(after_a_planted_stop=stopped)
    del opt, m
    torch.cuda.empty_cache()
    m, tried = trained(TF).to(dev).eval(), {}
    for name, crops, draws, foreign, at_once in (("the best one", rows, 0, False, rows), ("the best one, more crops at once", more, 0, False, more), ("9 a crop", 2 * (more // (1 + DRAWS)), DRAWS, False, more),
                                                 ("3 a crop", more // 3, 2, False, more), ("behind another crop's L1 map", rows, 0, True, rows)):       # every shape that this arm asks of the card
        c, h = writers(m, x[:crops, 0], draws, 1, first[:, 0].roll(1, 0) if foreign else None, at_once)
        if name == "the best one":
            first, control = c[:, 0], beside_pass(m, x[:crops], c[:, 0].roll(1, 0))
        if name == "9 a crop":
            k = min(12, crops)
            drawn = {"drawn sequences": surprise(m, x[:k].repeat_interleave(DRAWS, 0), c[:k, 1:].flatten(0, 1)), "control, the most probable ones": surprise(m, x[:crops], c[:, 0])}
        tried[name] = h | beside_pass(m, x[:crops], c[:, 0], LV[1:] if foreign else LV) | {"sequences a second": crops * (1 + draws) / h["seconds_in_batches"]}
        say(**{name: tried[name]})
    say(control_behind_the_next_crops_codes=control, nats_a_cell_less_probable_than_draws=drawn)
    nine, many = tried["9 a crop"], tried["9 a crop"]["sequences a second"]
    draw, q = K.Maps(dev, *([2] if small_ else [])), C(v[:512], 3)
    draw(q[:32], 3)
    t0 = time.time()
    draw(q, 3).cpu()
    maps, start = len(q) / (time.time() - t0), min(how["seconds_beside"], nine["seconds_beside"])      # the one that did not hang, if one did
    peaks = {"training": peak, "writing beside the optimizer": how["GB_on_the_card"], "writing 9 a crop": nine["GB_on_the_card"]}
    r = {"when": TF.now(), "gpu": gpu, "seconds_a_step": step, "seconds_a_loss_pass": loss_pass, "sequences_a_second": {"the best one": one, "9 a crop": many}, "maps_a_second": maps,
         "seconds_a_writing_beside_its_batches": start, "peak_GB": peaks, "loss": [loss[0], loss[-1]], "steps_skipped": skipped, "half_against_full_precision": e, "a_planted_stop": stopped,
         "every shape against one complete pass": tried, "control, the next crop's codes": control, "nats a cell less probable than draws": drawn, "hung by itself": sum(q["hung"] for q in (how, stopped, *tried.values())) - 1,
         "limits": {"another code, % at most": OTHER, "NEAR, nats": NEAR, "further behind, % at most": FAR, "draws, standard errors at most": DRAWN, "hours": LIMIT}, "code_sha256": CODE}
    r["cuts"] = cuts(step, loss_pass, one, many, maps, start)
    r["failed"] = [q for q, v in {"numbers": all(map(math.isfinite, loss[5:])), "half precision": e < 0.05, "memory": max(peaks.values()) < 11.5, "the planted stop": stopped["that differ"] == 0 and stopped["hung"] >= 1 and stopped["starts"] >= 2,
                                  **{f"one pass, {q}": holds(v) for q, v in tried.items()}, "control, the next crop's codes": not holds(control), "draws": abs(drawn["drawn sequences"]["standard errors"]) <= DRAWN,
                                  "control, draws": abs(drawn["control, the most probable ones"]["standard errors"]) > DRAWN, "hours": r["cuts"]["fits"]}.items() if not v]
    r["ok"] = not r["failed"]
    TF.put(OUT / f"cost_{a.expect_gpu.replace(' ', '')}.json", r)
    if r["ok"]:
        TF.put(OUT / "PLAN.json", r["cuts"])
    print(json.dumps(r, indent=1))
    return 0 if r["ok"] else 1


# --------------------------------------------------------------------------------------------------------- the gate
def cmd_ref(a) -> int:
    """`.venv`: our repo's own dataset and transformers' own model, on four training crops in four orientations."""
    import torch
    from eo.data import map_vocab as MV
    from eo.data import mm5b_dataset as M
    from transformers import LlamaForCausalLM
    import consistency_step6_pix as PX
    lay = MV.for_total(85680)
    ds = M.MM5BDataset(M.MM5BSpec(split="train", fmt="123", root=PX.ROOT5, base_vocab=lay.base_vocab, map_layout=lay.name), seed=42, batch=32)
    t = ds.views[(ds.views.labelled > 0.3) & (ds.views.labelled < 0.8)] if "labelled" in ds.views else ds.views
    views = [int(t[t.k == k].view.iloc[i]) for i, k in ((10, 0), (900, 3), (1900, 5), (2900, 6))]
    x = [ds.sequence(v, fmt="123") for v in views]
    ids, pos, am, lab = (torch.stack([q[k] for q in x]) for k in ("input_ids", "position_ids", "attention_mask", "labels"))
    m = LlamaForCausalLM.from_pretrained(S.N6, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    with torch.no_grad():
        h = m.model(input_ids=ids, position_ids=pos, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "ref.npz", views=np.array(views), ids=ids.numpy(), positions=pos.numpy(), attention=am.numpy(), labels=lab.numpy(), states=torch.stack([h[i] for i in S.TAKE]).numpy())
    print("ref", views, tuple(ids.shape))
    return 0


def q1_q2() -> tuple:
    import torch
    z, TF = np.load(OUT / "ref.npz"), swap()
    D, m, row = TF.Data("tokens"), network(TF, 42).eval(), torch.tensor(base_ids())
    x = torch.from_numpy(np.stack([D.image(v) for v in z["views"]]))
    ids, n = tokens(x), 4 * BLOCK
    named = np.full((len(x), n), -100)
    for k in LV:
        named[:, np.arange(n)[READ[k]] + 1] = row[S2 + x[:, k].reshape(len(x), G)].numpy()
    ends = np.zeros(n, bool)
    ends[[BLOCK * (k + 1) - 1 for k in LV]] = True                                    # EO_MAP, a target of our own way and not of this arm
    same = {"rows": np.array_equal(row[ids].numpy(), z["ids"]), "places": np.array_equal(z["positions"], np.broadcast_to(np.arange(n), (len(x), n))) and bool((z["attention"] == 1).all()),
            "targets": np.array_equal(named[:, ~ends], z["labels"][:, ~ends]), "an end token closes each map": set(z["labels"][:, ends].ravel().tolist()) == {int(row[EO])}}
    q1 = {"ok": all(same.values()), "ctrl": not np.array_equal(row[tokens(x[:, [0, 3, 2, 1]])].numpy(), z["ids"]), "failed": [k for k, v in same.items() if not v]}
    places = np.concatenate([np.arange(n)[READ[k]] for k in LV])
    with torch.no_grad():
        got, other = (torch.stack([m.encoder.states(tokens(q))[i] for i in S.TAKE]).numpy() for q in (x, torch.cat([x[:, :1], x[:, 1:].roll(1, 0)], 1)))
        read = forward(m, x)
    err = lambda p: float(max(np.linalg.norm(a[:, places] - b[:, places]) / np.linalg.norm(b[:, places]) for a, b in zip(p, z["states"])))
    kept = all(np.array_equal(read[k].numpy(), got[-1][:, READ[k]]) for k in LV)
    e, c = err(got), err(other)
    old = O_CODE["network"](TF, 42).state_dict()
    new = m.state_dict()
    first = all(torch.equal(new[k][:len(v)] if "embed" in k else new[k], v) for k, v in old.items()) and set(old) == set(new)
    fine = bool(np.isfinite(z["states"]).all() and np.isfinite(got).all())
    return q1, {"ok": fine and e < 1e-4 and kept and first, "ctrl": c > 100 * max(e, 1e-6), "error": e, "another crop's codes": c, "the states that are read": kept, "first weights are O_code's": first}


def small(n: int = 2, seed: int = 0):
    """A few training crops with partly labelled cells, their labels, and the network at its first weights, in full precision."""
    import torch
    TF = swap()
    D = TF.Data("tokens")
    v = D.v[(D.v.split == "train") & (D.v.labelled > 0.3) & (D.v.labelled < 0.8)].view.to_numpy()[seed::997][:n]
    x, y = (torch.from_numpy(np.stack([f(q) for q in v])) for f in (D.image, D.label))
    return TF, network(TF, 42).eval(), v, x, y


def q3() -> dict:
    import torch
    TF, m, v, x, y = small()
    with torch.no_grad():
        h = m.encoder.states(tokens(x))[-1].numpy()
        o = scores(m, forward(m, x))
    w = K.labelled(y)
    got = {k: float(q) for k, q in K.code_loss(o, {k: x[:, k].reshape(len(x), G) for k in LV}, w).items()}

    def by_hand(k, weight=lambda n: n):
        W, b, s = m.levels[f"L{k}"].head.head[-1].weight.detach().numpy()[:, :, 0, 0].astype(np.float64), m.levels[f"L{k}"].head.head[-1].bias.detach().numpy().astype(np.float64), 0.0
        for c in range(len(x)):
            for i in range(G):
                n = int((y[c, 16 * (i // 14):16 * (i // 14) + 16, 16 * (i % 14):16 * (i % 14) + 16] > 0).sum())
                q = W @ h[c, BLOCK * k + i].astype(np.float64) + b                    # the token before the code
                s += weight(n) * (np.logaddexp.reduce(q) - q[int(x[c, k, i // 14, i % 14])])
        return s
    near = lambda a, b: abs(a - b) < 1e-4 * abs(b)
    empty = w == 0
    moved = {k: q.clone() for k, q in o.items()}
    for q in moved.values():
        q[:, 0][empty] += 9.0
    same = {k: float(q) for k, q in K.code_loss(moved, {k: x[:, k].reshape(len(x), G) for k in LV}, w).items()} == got
    return {"ok": all(near(got[k], by_hand(k)) for k in LV) and same and bool(empty.any()), "ctrl": not any(near(got[k] / float(w.sum()), by_hand(k, lambda n: float(n > 0)) / float((w > 0).sum())) for k in LV),
            "cells without a label": int(empty.sum()), "loss": got}


def q4() -> dict:
    import torch
    _, m, _, x, _ = small(1)
    z = x.clone()
    z[0, 2, 3, 8] = (z[0, 2, 3, 8] + 1) % N                                           # L2, cell 50
    p = x.clone()
    p[0, 0, 13, 13] = (p[0, 0, 13, 13] + 1) % 15360                                   # the image's last token
    with torch.no_grad():
        a, b, c = (scores(m, forward(m, q)) for q in (x, z, p))
    d = lambda q: {k: (a[k] - q[k]).abs().amax(1)[0] / a[k].std() for k in LV}
    b, c = d(b), d(c)
    before = max(float(b[1].max()), float(b[2][:51].max()))
    after = min(float(b[2][51:].min()), float(b[3].min()))
    image = min(float(c[k].min()) for k in LV)
    # the map rows are untrained at the first weights, so one code moves later scores little: every one of them must move, by more than float noise (1e-6)
    return {"ok": before < 1e-6 and image > 1e-5, "ctrl": after > 1e-5, "largest change up to the code itself": before, "smallest change after it": after, "smallest change with the image's last token": image}


def q5() -> dict:
    import torch
    _, m, _, x, _ = small(2)
    err = lambda p, q: float((p - q).norm() / (q - q.mean(1, keepdim=True)).norm())

    def both(**kw) -> tuple:
        seen = []
        c = write(m, x[:, 0], 1, 7, look=lambda k, i, q, st: seen.append(q.clone()), **kw)
        z = torch.cat([x[:, None, :1].expand(2, 2, 1, 14, 14), c.view(2, 2, 3, 14, 14)], 2).reshape(4, 4, 14, 14)
        with torch.no_grad():
            s = scores(m, forward(m, z))
        lv = LV if "given" not in kw else LV[1:]
        t = torch.stack(seen, 2).view(4, N, len(lv), G)
        one = torch.stack([s[k] for k in lv], 2)
        greedy = torch.equal(t[[0, 2]].argmax(1), c[:, 0, -len(lv):].reshape(2, len(lv), G))
        return err(t, one), err(t.roll(2, 0), one), greedy, c
    a, other, g1, c = both()
    given = x[:, 1].reshape(2, G).roll(1, 0)
    b, _, g2, c2 = both(given=given)
    kept = torch.equal(c2[:, 0, 0], given) and torch.equal(c2[:, 1, 0], given)
    return {"ok": max(a, b) < 1e-3 and g1 and g2 and kept, "ctrl": other > 100 * max(a, b, 1e-6), "error": a, "behind a given L1 map": b, "another crop's states": other, "the first sequence holds the most probable codes": g1 and g2, "a given map stays": kept}


def q6() -> dict:
    import torch
    _, m, _, x, _ = small(3)
    depth, m.encoder.layers, S.DEPTH = S.DEPTH, m.encoder.layers[:3], 3               # three layers do: which numbers a code is drawn with is not the encoder's doing
    try:
        # the writing in a process of its own: three batches of a crop, a best and two drawn sequences each; the first process stops for good inside the second batch
        plain, other = (written(m, x[:, 0], 2, s, rows=3) for s in (42, 43))
        stopped, how = writers(m, x[:, 0], 2, 42, rows=3, quiet=60, plant=1)
        after, found = writers(m, x[:, 0], 2, 42, rows=3, quiet=60, plant=1)          # the same command after a death: it finds what is there
        behind, b2 = (q(m, x[:, 0], 2, 42, x[:, 1].reshape(3, G), 3) for q in (written, lambda *z: writers(*z)[0]))
        first = write(m, x[1:2, 0], 2, batch_seed(42, 0))                             # the second batch under the first one's random numbers
        # two batches of two crops: the last one holds the third crop and, to fill it up, the first
        filled, f2 = (q(m, x[:, 0], 2, 42, None, 6) for q in (written, lambda *z: writers(*z)[0]))
        last = write(m, x[[2, 0], 0], 2, batch_seed(42, 2))
        # planted probabilities
        for k in LV:
            c = m.levels[f"L{k}"].head.head[-1]
            c.weight.data.zero_()
            c.bias.data.fill_(-30.0)
            c.bias.data[torch.tensor([7, 100, 4000])] = torch.tensor([0.5, 0.3, 0.2]).log()
        a, b, c = (written(m, x[:1, 0], DRAWS, s) for s in (42, 42, 43))
    finally:
        S.DEPTH = depth
    d = a[:, 1:]
    share = [float((d == q).float().mean()) for q in (7, 100, 4000)]
    lv = [float((d[:, :, j] == 7).float().mean()) for j in range(3)]
    g, p = (lambda s: torch.Generator().manual_seed(s)), (3 * torch.randn(500, N, generator=torch.Generator().manual_seed(5))).softmax(-1)
    drawn = lambda s: draw_one(p, g(s))
    ok = {"shape": tuple(a.shape) == (1, 9, 3, G), "shares": max(abs(s - q) for s, q in zip(share, (0.5, 0.3, 0.2))) < 0.03, "every level draws": max(abs(q - 0.5) for q in lv) < 0.05, "the first is the best": bool((a[:, 0] == 7).all()),
          "a seed repeats": torch.equal(a, b), "sequences differ": all(not torch.equal(d[0, i], d[0, j]) for i in range(8) for j in range(i)),
          "a draw is torch.multinomial's": all(torch.equal(drawn(s), torch.multinomial(p, 1, generator=g(s))[:, 0]) for s in range(8)),
          "a stopped writing gives the same codes": torch.equal(plain, stopped) and (how["hung"], how["starts"], how["found"]) == (1, 2, 0), "a finished batch is found again": torch.equal(plain, after) and (found["starts"], found["found"]) == (0, 3),
          "behind a given L1 map too": torch.equal(behind, b2) and torch.equal(behind[:, 1, 0], x[:, 1].reshape(3, G)),
          "the last batch is filled up": torch.equal(filled, f2) and len(filled) == 3 and torch.equal(filled[2], last[0])}
    ctrl = {"another seed": not torch.equal(a, c), "another seed's draws": not torch.equal(drawn(0), drawn(1)), "a stopped writing against another seed's": not torch.equal(stopped, other) and torch.equal(stopped[:, 0], other[:, 0]),
            "a batch under another batch's random numbers": not torch.equal(stopped[1:2], first) and torch.equal(stopped[1:2, 0], first[:, 0]),
            "what fills a batch is not returned": not torch.equal(filled[2], last[1])}
    return {"ok": all(ok.values()), "ctrl": all(ctrl.values()), "failed": [k for k, v in (ok | ctrl).items() if not v], "shares": share, "the stopped writing": how}


def q7() -> dict:
    import torch
    import consistency_step6_read as R
    g = torch.Generator().manual_seed(0)
    one = lambda: torch.randint(1, 5, (6, 14, 14), generator=g).repeat_interleave(16, 1).repeat_interleave(16, 2).to(torch.uint8)
    parent = {2: torch.from_numpy(R.P12.astype(np.int64)), 3: torch.from_numpy(R.P1.astype(np.int64))}
    child = {k: torch.tensor([0] + [int((p == c).nonzero()[0]) for c in range(1, 5)]) for k, p in parent.items()}
    own, given, noise, on = one(), one(), one(), torch.rand(6, 224, 224, generator=g) < 0.6
    out = {}
    for k in (2, 3):
        w = lambda coarse: torch.where(torch.rand(coarse.shape, generator=g) < 0.8, child[k][coarse.long()], child[k][noise.long()])      # a writer that fits in most places
        mine = w(own)
        half = torch.where(torch.rand(own.shape, generator=g) < 0.5, w(given), w(own))
        out[k] = {n: follow(own, given, mine, t, parent[k], on)["follow"] for n, t in (("copies", w(given)), ("ignores", w(own)), ("half", half))}
    # the measure on a crop's own draws: eight L1 maps, and L2 and L3 that keep to their own draw's, to none, or to their own in half of the pixels
    coarse, truth = torch.stack([one() for _ in range(8)], 1), (on * 5).numpy().astype(np.uint8)
    for n, share in (("copies", 1.0), ("ignores", 0.0), ("half", 0.5)):
        base = torch.where(torch.rand(coarse.shape, generator=g) < share, coarse, coarse.roll(1, 1) if n != "ignores" else torch.stack([one() for _ in range(8)], 1))
        z = of_draws([coarse.numpy(), child[2][base.long()].numpy().astype(np.uint8), child[3][base.long()].numpy().astype(np.uint8)], truth, np.zeros(6, np.int64), 1)["keep"][0]
        for j, k in enumerate((2, 3)):
            out[k][f"{n}, draws"] = float((z[j, 1] - z[j, 2]) / (z[j, 0] - z[j, 2]))
    near = lambda n, v: all(abs(out[k][x] - v) < (0.03 if x == n else 0.08) for k in (2, 3) for x in (n, f"{n}, draws"))
    return {"ok": near("copies", 1) and near("ignores", 0) and near("half", 0.5), "ctrl": not any(near(n, v) for n, v in (("copies", 0), ("ignores", 1), ("half", 0), ("half", 1))), "got": out}


def walk(row, code) -> list:
    """steps() along an arm that gets done: what it asks for first, and how many steps it still counts."""
    import tempfile
    global OUT
    keep, state_, chosen_, out = OUT, O_CODE["state"], O_CODE["chosen"], []
    O_CODE["state"], O_CODE["chosen"] = (lambda: code), (lambda: ["c_s42", "c_s43"])

    def put(f: str, **kw) -> None:
        (OUT / f).parent.mkdir(parents=True, exist_ok=True)
        (OUT / f).write_text(json.dumps(kw))
    try:
        with tempfile.TemporaryDirectory() as t:
            OUT = Path(t)
            out.append(steps()[0])
            put("cost_TITANV.json", ok=True, code_sha256="another version")
            out.append(steps()[0])
            put("cost_TITANV.json", ok=True, code_sha256=CODE)
            for s in SEEDS:
                out.append(steps()[0])
                put(f"runs/{row(s)[0]}/done.json", **row(s)[1])
            out.append(len(steps()))
            put("PLAN.json", draws={"score": DRAWS, "loss": 2}, selection_step=1)
            out.append(len(steps()))
            for s in SEEDS:
                put(f"foreign/{row(s)[0]}.json")
            out.append(steps()[0].split()[0])
            for q in steps():
                x = q.split()
                put(f"runs/{x[2]}/maps_test_{x[4]}/metadata.json" if x[0] == "predict" else f"apart/{x[2]}_{x[4]}/metadata.json")
            out.append(len(steps()))
    finally:
        OUT, O_CODE["state"], O_CODE["chosen"] = keep, state_, chosen_
    return out


def q8() -> dict:
    import tempfile
    global OUT
    keep, state_, chosen_, got = OUT, O_CODE["state"], O_CODE["chosen"], {}
    row = lambda s, lr=1e-4, **kw: (NAME.format(lr, s), {"run": NAME.format(lr, s), "cfg": {"lr": lr, "seed": s, "smoke": None}, "diverged": None, "reread_ok": True, "wrong_image_ok": True, "top_ok": True} | kw)
    code = {"choice": 1e-4, "searched": False}
    cases = {"codes unfinished": ({"run": (1e-4, 43)}, []), "nothing yet": (code, []), "one run short": (code, [row(42)]), "finished": (code, [row(42), row(43)]), "at the searched rate": (code | {"choice": 2e-5, "searched": True}, [row(42), row(43)]),
             "lost its gradients": (code, [row(42, diverged={"epoch": 3})]), "a failed control": (code, [row(42, top_ok=False)])}

    def ask(f):
        try:
            return f()
        except SystemExit as e:
            return "stops: " + str(e)[:5]
    try:
        for name, (c, runs) in cases.items():
            with tempfile.TemporaryDirectory() as t:
                OUT = Path(t)
                O_CODE["state"], O_CODE["chosen"] = (lambda c=c: c), (lambda: ["x", "y"])
                for n, d in runs:
                    (OUT / "runs" / n).mkdir(parents=True)
                    (OUT / "runs" / n / "done.json").write_text(json.dumps(d))
                r = ask(state)
                who = NAME.format(1e-4, 42)
                shut = ask(lambda: allowed("test", who, chosen()))
                (OUT / "GO_TEST").write_text("")
                got[name] = [r if isinstance(r, str) else r.get("run") or "choice", ask(chosen), shut is None, ask(lambda: allowed("test", who, chosen())) is None]
    finally:
        OUT, O_CODE["state"], O_CODE["chosen"] = keep, state_, chosen_
    names, went = [NAME.format(1e-4, s) for s in SEEDS], walk(row, code)
    want = {"codes unfinished": ["stops: WAITS"] * 2 + [False, False], "nothing yet": [(1e-4, 42), "stops: the a", False, False], "one run short": [(1e-4, 43), "stops: the a", False, False], "finished": ["choice", names, False, True],
            "at the searched rate": [(2e-5, 42), "stops: the a", False, False], "lost its gradients": ["stops: STOP "] * 2 + [False, False], "a failed control": ["stops: STOP "] * 2 + [False, False]}
    h = lambda **kw: cuts(*({"step": 0.9, "loss_pass": 18.0, "one": 40.0, "many": 40.0, "maps": 297.0, "start": 15.0} | kw).values())
    by = hours(0.9, 18.0, 40.0, 40.0, 297.0, 15.0)
    hand = 2 * (25 * (316 * 0.9 + 18 + 1788 / 40 + 3 * 1788 / 297) + 2 * (18 + 2 * 1788 / 40 + 9 * 1788 / 297) + 1788 * 5 / 3 / 40 + 5 * 1788 / 297 + 2 * (3389 * 10 / 40 + 3389 * 30 / 297) + 48 * 3389 / 297 + 600 + (25 + 4 + 2 + 4) * 15) / 3600
    order = [h()["cut"], h(step=1.1)["cut"][-5:], h(step=1.4)["cut"][-5:], h(step=1.5, one=25.0, many=25.0)["cut"][-5:], h(step=1.7, one=20.0, many=20.0)["fits"]]
    bounds = [8 < hours(1.1, 18.0, 40.0, 40.0, 297.0, 15.0) < 10, 8 < hours(1.4, 18.0, 40.0, 40.0, 297.0, 15.0, 2) < 10, hours(1.5, 18.0, 25.0, 25.0, 297.0, 15.0, 2) > 10, hours(1.7, 18.0, 20.0, 20.0, 297.0, 15.0, 2, 2) > 10]
    fewer = by - hours(0.9, 18.0, 40.0, 40.0, 297.0, 15.0, 2) - 2 * 100 / 3600           # and one step a seed that need not start
    ok = {"runs": got == want, "hours by hand": abs(by - hand) < 1e-9, "what the first cut saves": abs(fewer - 2 * (3389 * 6 / 40 + 3389 * 18 / 297 + 24 * 3389 / 297) / 3600) < 1e-9,
          "cuts in the rule's order": order == ["nothing", "there", "there", "crops", False] and all(bounds), "steps": went == ["cost", "cost", f"train --lr 0.0001 --seed 42", f"train --lr 0.0001 --seed 43", 2 + 4 + 4, 2 + 4 + 2, "predict", 0]}
    return {"ok": all(ok.values()), "ctrl": got["one run short"] != got["finished"], "failed": [k for k, v in ok.items() if not v] + [k for k in want if got[k] != want[k]], "hours": by, "order": order, "got": {k: got[k] for k in want if got[k] != want[k]}}


def q9() -> dict:
    """Planted numbers for every sentence; then thousands of random intervals, each sentence held against its numbers by a reader of its own."""
    import terramind_ft_read as RD
    c = lambda d, lo, hi, g=0.5: {"difference": d, "ci": [lo, hi], "largest_seed_gap": g, "over_gaps": abs(d) > g}
    P = {"fewer": c(-4, -6, -2), "more": c(4, 2, 6), "ruled out": c(0, -1, 1), "open": c(-1, -4, 2)}
    P2 = P | {"small": c(-1.5, -2.0, -0.8, 1.7), "near": c(-1.5, -2.6, -0.4)}         # an advantage within a seed gap; one no larger than accuracy's shift
    ok = {"words": all(word(v) == k for k, v in P.items()) and [word(x) for x in (c(-1, -LOW, 0.5), c(0, -1, 1, 2.5), c(-4, -6, -2, 5), P2["small"], c(1, 0.2, 2, 1.5))] == ["open", "open", "open", "ruled out", "ruled out"]}
    A, V, F, U, B, O, OV, T = ("one pass against classes", "the vote against classes", "the free way", "one pass against UPerNet decoders", "both kinds of heads", "one pass against codes named apart", "the vote against codes named apart", "both together")

    def play(b, d, v="fewer", ab="fewer", ad="fewer", av="fewer", ub="ruled out", ud="ruled out", kept="", wrong=30.0, cut=False) -> dict:
        C = {"three linear layers": {"best": P2[b], "draw": P2[d], "vote": P2[v]}, "three UPerNet decoders": {"best": P2[ub], "draw": P2[ud]}, "codes named apart": {"best": P2[ab], "draw": P2[ad], "vote": P2[av]}}
        if cut:
            C["three linear layers"].pop("vote"), C["codes named apart"].pop("draw"), C["codes named apart"].pop("vote")
        w = {("seq", k): wrong for k in ("best", "draw", "vote")} | {(s, k): 27.0 for s in C for k in ("best", "draw", "vote")}
        return one_save(C, w, {"lin path": 73.1, "vote": 66.0, "code path": 68.0}, kept)
    null = "On MM-5B, writing the three levels in one sequence does not make our decoder contradict itself less by more than 2.1 points where it gets L3 wrong, against three linear layers with the same training (two seeds)"
    x = play("ruled out", "ruled out", kept="yes")
    ok["the null"] = x[A][:2] == (null, ", although its finer levels follow the coarse map it wrote") and x[V][0] == "Where L3 is wrong, one pass gives no advantage of more than 2.1 points; a vote of 8 sequences contradicts itself less than the linear layers (two seeds, not confirmed by a third)" \
        and play("small", "small")[A][0] == null
    ok["the null, its map not used"] = [play("ruled out", "open", kept=k)[A][1] for k in ("no", "broken", "")] == [THEN["no"], "", ""]
    x = play("fewer", "fewer")
    ok["the lead"] = x[A][:2] == ("On MM-5B, our decoder contradicts itself less where it gets L3 wrong when it writes its three levels in one sequence, coarse to fine, than when three linear layers name the classes, with the same training (two seeds, not confirmed by a third)", "") and not x[V][3]
    ok["both kinds of heads"] = all((B in play(b, d, ub=e, ud=f)) == (b == d == e == f == "fewer") for b in P for d in P for e in P for f in P) and play("fewer", "fewer", ub="fewer", ud="fewer")[B][0] == HEADS
    ok["a lead that does not read its map"] = all((UNREAD in play(b, d, ab=e, ad=f, kept="no")[k][1]) == q for b in P for d in P for e in P for f in P for k, q in ((A, "fewer" in (b, d)), (O, "fewer" in (e, f)), (T, b == d == "fewer" or e == f == "fewer"))) \
        and UNREAD in play("fewer", "fewer", ub="fewer", ud="fewer", kept="no")[B][1] and not any(UNREAD in q[1] for k in ("yes", "in part", "broken", "") for q in play("fewer", "fewer", kept=k).values())
    x, y, z_ = play("open", "open"), play("ruled out", "ruled out", v="open"), play("open", "open", v="ruled out")
    ok["open in both ways, a vote that helps"] = x[V][0] == "Where L3 is wrong, a vote of 8 sequences contradicts itself less than the linear layers (two seeds, not confirmed by a third)" and "gives no advantage" not in " ".join(q[0] for q in x.values()) and "is not ruled out" in x[A][0]
    ok["ruled out, a vote that does not help"] = y[V][0] == "Where L3 is wrong, a vote of 8 sequences against the linear layers: no advantage was found, and one of more than 2.1 points is not ruled out" and z_[V][0].endswith("linear layers: an advantage of more than 2.1 points is ruled out (two seeds)") \
        and y[F][:2] == ("By the best path of the tree, three linear layers reach no contradiction at all in one pass", ", with all three levels right in 73.1% of the pixels, against 66.0% for the vote of 8 sequences")
    ok["no advantage only after ruled out or more, twice"] = all(("one pass gives no advantage" in t, "no advantage of more than 2.1 points;" in t) == (b == d and b in ("ruled out", "more") and v == "fewer", b == d == "ruled out" and v == "fewer") for b in P for d in P for v in P for t in [play(b, d, v=v)[V][0]])
    ok["two different words"] = play("fewer", "ruled out")[A][0] == "On MM-5B, where L3 is wrong, one sequence against three linear layers with the same training: with its most probable codes it contradicts itself less; with drawn codes an advantage of more than 2.1 points is ruled out (two seeds, not confirmed by a third)" \
        and play("open", "ruled out")[A][0].endswith("is ruled out (two seeds)") and THEN["yes"] not in play("fewer", "open", kept="yes")[A][1]
    ok["drawn apart, chance"] = all((CHANCE in play("open", "open", ab=b, ad=d)[O][0]) == (d == "fewer" and b != "fewer") for b in P for d in P) and all(CHANCE not in q[0] for k, q in play("ruled out", "fewer").items() if k != O)

    def shows(t: str) -> tuple:
        """What a sentence of the table "both together" claims, and what it denies, read from its words alone."""
        yes, _, no = t.partition("do not both show that")
        agree, less_ = "the levels agree more when they are written one after another", "one sequence contradicts itself less than three linear layers"
        return agree in yes, less_ in yes, agree in no or "comes from writing one after another" in no, less_ in no
    ok["both together"] = all(shows(play(b, d, ab=e, ad=f)[T][0]) == (m := e == f == "fewer", n := b == d == "fewer", not m, not n) for b in P for d in P for e in P for f in P)
    ok["the vote's partner"] = play("open", "open")[OV][:2] == ("Where L3 is wrong, a vote of 8 sequences contradicts itself less than a vote over codes named apart (two seeds, not confirmed by a third). By the best path of the tree through the same 8 draws, codes named apart have no contradiction at all",
                                                                ", with all three levels right in 68.0% of the pixels, against 66.0% for the vote of 8 sequences")
    ok["every sentence says where it counts"] = all("L3 is wrong" in q[0] or "gets L3 wrong" in q[0] for b in P for d in P for e in P for k, q in play(b, d, v=e, ab=e, ad=b, av=d, ub=d, ud=e).items() if k != F)
    # accuracy
    far, shift = "; our control does not cover that, and accuracy may have helped or hurt it", "the difference is no larger than the shift between arms of one design that differ only in accuracy"
    x = play("ruled out", "ruled out", wrong=44.0)
    ok["accuracy, outside the control"] = [x[k][1] for k in (A, V, T)] == [f". One sequence has a level wrong in 44% of the pixels with its most probable codes and 44% with drawn codes, against 27% for the linear layers{far}", f". The vote has a level wrong in 44% of the pixels, against 27% for the linear layers{far}",
                                                                           f". One sequence has a level wrong in 44% of the pixels, against 27% for codes named apart and 27% for the linear layers{far}"] and play("fewer", "fewer", ub="fewer", ud="fewer", wrong=44.0)[B][1].count(far) == 1
    x = play("near", "near")
    ok["accuracy, both ways the same"] = x[A][1] == f". In both ways of reading, {shift}" and x[T][1] == f". The difference from the linear layers is, in at least one way of reading, {shift[18:]}" and play("near", "fewer")[A][1] == f". With its most probable codes, {shift}"
    N_ = "codes named apart"
    one = lambda **w: asides({N_: {"best": P["ruled out"], "draw": P2["near"]}}, {("seq", "best"): 30.0, ("seq", "draw"): 30.0, (N_, "best"): 27.0, (N_, "draw"): 27.0} | {tuple(k.split("_")) if k[0] == "s" else (N_, k): v for k, v in w.items()}, [(N_, "best"), (N_, "draw")])
    ok["accuracy, one way at a time"] = one() == (f". With drawn codes, {shift}", ("", "shift")) and one(seq_draw=26.0) == ("", ("", "")) and one(seq_best=40.0)[0] == f". One sequence has a level wrong in 40% of the pixels with its most probable codes, against 27% for codes named apart{far}. With drawn codes, {shift}" \
        and one(seq_best=40.0, seq_draw=41.0, best=56.0, draw=57.0) == (f". One sequence has a level wrong in 40% of the pixels with its most probable codes and 41% with drawn codes, against 56 to 57% for codes named apart{far}", ("outside", "outside"))
    ok["accuracy, what the control covers"] = [accuracy(q, x, y) for q, x, y in ((P2["near"], 30.0, 27.0), (P2["near"], 26.0, 27.0), (P["fewer"], 30.0, 27.0), (P["ruled out"], 33.0, 27.0), (P["ruled out"], 30.0, 13.0), (P["ruled out"], 31.0, 15.0), (P["ruled out"], 32.0, 17.0))] == ["shift", "", "", "outside", "outside", "outside", ""]
    ok["its own coarse map"] = [keeps({"L2": q, "L3": q}, {"L2": (0.0, r), "L3": (0.0, 0.0)}) for q, r in (((0.9, 0.5), 0.0), ((0.1, 0.0), 0.05), ((0.9, 0.4), 0.0), ((0.9, 0.9), 0.2))] == ["yes", "no", "in part", "broken"]
    # the two saves
    none, plays = "no such maps were drawn", {(b, d): play(b, d, ub=b, ud=d) for b in P for d in P}
    fine = True
    for p, x in plays.items():
        for q, y in plays.items():
            r = two_saves(x, y, True)
            fine &= (V in r) == (p != ("fewer", "fewer")) and set(r) == set(x) - ({V} if V not in r else set()) and all(none not in str(v[1]) for v in r.values())
            fine &= all((v[1] is None) == (k in y and y[k][0] == x[k][0]) and v[0] == "".join(x[k][:2]) for k, v in r.items()) and all(v[1] == "".join(y[k][:2]) for k, v in r.items() if k in y and v[1])
            fine &= p != ("fewer", "fewer") or (r[B][1] is None) == (q == p) and r[B][1] in (None, "this is not shown")
    ok["the two saves, 256 pairs"] = fine
    r = two_saves(play("fewer", "open", ub="open", kept="yes"), play("fewer", "open", ub="open", cut=True), False)
    ok["what the hours cut"] = {k: v[1] for k, v in r.items()} == {A: None, U: None, V: none, F: "no vote was drawn there", O: none, OV: none, T: none} and two_saves(play("fewer", "fewer", ub="fewer", ud="fewer"), play("open", "open", cut=True), False)[B][1] == "this is not shown"
    s_, t_ = play("fewer", "fewer", kept="yes"), play("fewer", "fewer", wrong=45.0)
    ok["the same words, another remark"] = two_saves(s_, t_, True)[A] == (s_[A][0], "the same" + t_[A][1]) and two_saves(t_, s_, True)[A][1] == "the same, and there no remark on accuracy is needed" and two_saves(t_, play("fewer", "fewer", wrong=46.0), True)[A][1] is None
    ok["its own map, said of its own save"] = two_saves(play("open", "open", kept="yes"), play("open", "open"), True)[A] == ("".join(play("open", "open", kept="yes")[A][:2]), None) and THEN["yes"] not in two_saves(play("fewer", "fewer"), play("open", "open"), True)[A][1]
    # random intervals: what a sentence says of each way of reading, against the numbers
    z = np.random.default_rng(1)
    draw = lambda: (lambda d, g: c(d, d - z.exponential(2.0), d + z.exponential(2.0), g))(z.normal(0, 3), z.exponential(1.2))
    less, more, out = (lambda q: q["ci"][1] < 0 and abs(q["difference"]) > q["largest_seed_gap"]), (lambda q: q["ci"][0] > 0 and abs(q["difference"]) > q["largest_seed_gap"]), (lambda q: q["ci"][0] > -2.1 and q["largest_seed_gap"] < 2.1)

    def true(t: str, q: dict) -> bool:
        if "is not ruled out" in t:
            return not less(q) and not more(q) and not out(q)
        if "is ruled out" in t or "itself less by more than 2.1 points" in t:
            return not less(q) and not more(q) and out(q)
        return less(q) if "itself less" in t else more(q) and "itself more" in t

    def said(t: str, b: dict, d: dict) -> bool:
        t = t.replace(CHANCE, "")
        if "with its most probable codes " in t:
            u, v = t.split("with its most probable codes ")[1].split("; with drawn codes ")
            return true(u, b) and true(v, d)
        return true(t, b) and true(t, d)

    def cast(t: str, b: dict, d: dict, v: dict) -> bool:
        if "one pass gives no advantage" in t:
            u, w = t.split("; a vote of 8 sequences ")
            return less(v) and w.startswith("contradicts itself less than ") and (all(not less(q) and not more(q) and out(q) for q in (b, d)) if u.endswith(" of more than 2.1 points") else more(b) and more(d))
        return true(t, v)
    pairs = [(draw(), draw(), draw()) for _ in range(4000)]
    ok["4,000 random pairs, every sentence true"] = all(said(against(s, {"best": word(b), "draw": word(d)}), b, d) for b, d, _ in pairs for s in SIDE)
    ok["4,000 random votes, every sentence true"] = all(cast(voted({"best": word(b), "draw": word(d)}, word(v)), b, d, v) for b, d, v in pairs)
    met = {(word(b), word(d)) for b, d, _ in pairs}
    ok["every pair of words was met"] = len(met) == 16 and any(word(b) == "ruled out" and b["ci"][1] < 0 for b, _, _ in pairs)
    texts = [*COST.values(), *GIVEN.values(), *OWN.values(), *TOGETHER.values(), *KEEPS.values()]
    ok["all sentences differ"] = len(set(texts)) == len(texts)

    def third(t: str, q: dict, T: dict) -> bool:
        far_ = max(abs(q["ci"][0]), abs(q["ci"][1])) >= 3 or q["largest_seed_gap"] >= 3
        if t in (T["not found"], T["within the bar"]):
            return q["ci"][0] <= 0 <= q["ci"][1] and far_ == (t == T["not found"])
        return not q["ci"][0] <= 0 <= q["ci"][1] and t.startswith(T["higher" if q["difference"] > 0 else "lower"]) and ("not a finding" in t) == (abs(q["difference"]) < 3 or abs(q["difference"]) <= q["largest_seed_gap"])
    ok["scores, random intervals"] = all(third(S.say(T_, q), q, T_) for b, d, _ in pairs for q in (b, d) for T_ in (COST, GIVEN, OWN))
    e = {k: z.normal(0, 0.8, 500) for k in ("lin", "code vote", "code best", "vote", "best", "own")}
    arm = lambda k, v: {q: {"point": v, "reps": v + e[k], "seeds": [v - 0.2, v + 0.2]} for q in S.KEYS}
    m = {"lin": arm("lin", 34.2), "code vote": arm("code vote", 30.0), "code best": arm("code best", 29.0), "vote": arm("vote", 25.0), "best": arm("best", 24.0), "own": arm("own", 23.4)}
    D, t = scores_say(m, RD)
    ok["scores"] = t["the parts"] == "Of +10.8 points at L3 by which three linear layers lead our own way, written coarse to fine, +4.2 go with the codes, +5.0 with writing them one after another and +1.6 with the training" and t["what writing one after another costs"] == COST["higher"] \
        and t["against our own way"] == OWN["not found"] and set(scores_say({k: v for k, v in m.items() if "vote" not in k}, RD)[1]) == {"what writing one after another costs", "what a user gives up"}
    low = scores_say(m | {"own": arm("own", 20.0)}, RD)[1], scores_say(m | {"own": arm("own", 34.0)}, RD)[1]
    ok["scores, a clear lead and no whole"] = low[0]["against our own way"] == OWN["higher"] and low[1]["against our own way"] == OWN["lower"] and low[1]["the parts"].startswith("The linear layers' lead") and low[0]["the parts"].startswith("Of +14.2 points")
    return {"ok": all(ok.values()), "ctrl": play("fewer", "fewer")[A] != play("ruled out", "ruled out")[A] and not true(CLAUSE["fewer"], P["more"]) and not said(against("three linear layers", {"best": "fewer", "draw": "open"}), P["open"], P["fewer"]),
            "failed": [k for k, v in ok.items() if not v], "the null": "".join(play("ruled out", "ruled out", wrong=44.0, kept="yes")[A][:2]), "its vote": play("ruled out", "ruled out")[V][0]}


def q12() -> dict:
    """Our own way's stored maps: Section 21's counts, scene by scene, and the two measures on a crop's draws."""
    import consistency_step6_read as R
    import terramind_ft_read as RD
    scene, n, truth, _ = crops()
    old, same = np.load(S.OUT / "among_wrong" / "among_wrong.npz"), {}
    for way, k in (("joint", "vote|-|42"), ("draw3", "sample3|-|42")):
        same[way] = np.array_equal(K.contradicting(maps_of("own", "ours_42", "-", way), truth, scene, n), old[k])
    x = of_draws(draws_of("own", "ours_42", "-"), truth, scene, n)
    all8 = sum(old[f"sample{j}|-|42"] for j in range(DRAWS))
    same["the halves add up to the 8 sequences"] = np.array_equal(x["halves"].sum(1)[:, 1:], all8[:, 2:])
    apart = [np.load(RD.MAPS5 / RD.OURS["ours_42"] / f"dir{k}_L{k}.npy", mmap_mode="r") for k in LV]
    few = np.arange(0, len(scene), 8)
    y = of_draws([{j: np.asarray(p[i]) for j, i in enumerate(few)} for p in apart], truth[few], scene[few], n)
    f = lambda q: [float((q["keep"][:, j, 1].sum() - q["keep"][:, j, 2].sum()) / (q["keep"][:, j, 0].sum() - q["keep"][:, j, 2].sum())) for j in (0, 1)]
    a, b = f(x), f(y)
    return {"ok": all(same.values()) and abs(a[0] - 0.90) < 0.03 and abs(a[1] - 0.87) < 0.03, "ctrl": max(map(abs, b)) < 0.02, "failed": [k for k, v in same.items() if not v], "own sequences follow their L1 map": a, "levels drawn apart": b}


def tiny(tag: str, *args, resume: bool = False, look: bool = False) -> dict:
    """Two epochs of two steps on the CPU, three layers deep, in this gate's own scratch folder; `look` also writes the selection maps of both saves (Q11), and writes in processes of its own,
    as on the card. The other runs do not, so equal scores say that both ways of writing agree."""
    import shutil
    import subprocess
    d = OUT / "gate_smoke" / tag
    if d.exists():
        shutil.rmtree(d)
    env = {k: v for k, v in os.environ.items() if k not in ("TMFT_OUT", "TMFT_SAME_OUT")} | {"TMFT_SEQ_OUT": str(d), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2"), "CUDA_VISIBLE_DEVICES": "", "TMFT_LAYERS": "3"} | ({"TMFT_WRITERS": "1"} if look else {})
    run = lambda *x: subprocess.run([sys.executable, __file__, *x], env=env, capture_output=True, text=True)
    go = lambda *x: run("train", "--lr", "1e-4", *args, "--smoke", "cpu", "--expect-gpu", "none", *x)
    if resume:
        z = go("--die-after", "1")
        assert z.returncode == 9, z.stderr[-3000:]
    z = go()
    if z.returncode or (resume and "resumed after epoch 1" not in z.stdout):
        raise SystemExit(f"{tag}: rc {z.returncode}\n{z.stdout[-1000:]}\n{z.stderr[-3000:]}")
    p = next((d / "runs").glob("*/done.json"))
    r = json.loads(p.read_text())
    if look:
        for x in (("predict", "--save", "score"), ("predict", "--save", "loss"), ("foreign",)):
            z = run(x[0], "--run", r["run"], *x[1:], "--smoke", "cpu", "--expect-gpu", "none")
            if z.returncode:
                raise SystemExit(f"{tag}, {x}: {z.stderr[-3000:]}")
        r["maps"] = looked(p.parent, r) | {"foreign": json.loads(next((d / "foreign").glob("*.json")).read_text())}
    shutil.rmtree(d)
    return r


def looked(rd: Path, r: dict) -> dict:
    """Q11: the scores of the written selection maps against the run's own; the drawn sequences' maps against their codes'."""
    import torch
    TF = swap()
    D = TF.PlainData("tokens")
    v = views_of(D, "val", True)
    y, up, out = torch.from_numpy(np.stack([D.label(x) for x in v])), {k: torch.from_numpy(q.astype(np.int64)) for k, q in TF.parents().items()}, {"n": len(v)}
    draw = K.Maps("cpu", 2)
    for sv, name in FILE.items():
        d = rd / f"maps_val_{sv}"
        z = {w: {f"L{k}": TF.score(K.confusion(torch.from_numpy(np.load(d / f"{w}_L{k}.npy")), y, up, k)) for k in LV} for w in ("best", "wrong")}
        c, p = np.load(d / "codes.npz")["drawn"], {k: Packed(d / f"drawn_L{k}.npz") for k in LV}
        out[sv] = {"best": z["best"] == r[f"{name}_reread"]["best"], "wrong": z["wrong"] == r[f"{name}_wrong_image_miou"], "another crop's differs": z["wrong"] != z["best"], "scores": z,
                   "drawn maps are their codes'": all(len(p[k]) == len(v) and p[k][1].shape == (DRAWS, 224, 224) and np.array_equal(p[k][1][:2], draw(c[1, :2, k - 1].astype(np.int64), k).numpy()) for k in LV)}
    return out


def q10_q11() -> tuple:
    from concurrent.futures import ThreadPoolExecutor
    jobs = {"whole": (("--seed", "42"), {"look": True}), "resumed": (("--seed", "42"), {"resume": True}), "other_seed": (("--seed", "43"), {})}
    with ThreadPoolExecutor(int(os.environ.get("JOBS", 1))) as ex:
        x = {k: v.result() for k, v in {k: ex.submit(tiny, k, *g, **kw) for k, (g, kw) in jobs.items()}.items()}
    h, look = {k: v["last_weights_sha256"] for k, v in x.items()}, x["whole"]["maps"]
    fine = all(not v["diverged"] and math.isfinite(v["best"]["ce"]) and v["encoder_moved"] and "vote" not in v and v["loop"] == O_CODE["code"] for v in x.values())
    return ({"ok": h["whole"] == h["resumed"] and x["whole"]["miou"] == x["resumed"]["miou"] and fine, "ctrl": h["other_seed"] != h["whole"], "main_memory_GB": max(v["main_memory_GB"] for v in x.values())},
            {"ok": all(look[s][w] for s in SAVES for w in ("best", "wrong", "drawn maps are their codes'")), "ctrl": all(look[s]["another crop's differs"] for s in SAVES), "crops": look["n"], "scores": look["score"]["scores"], "foreign": look["foreign"]})


def q13() -> dict:
    """The card's check in small, on the processor. Only the hours may fail, and both of its controls must be caught."""
    import shutil
    import subprocess
    d = OUT / "gate_smoke" / "cost"
    if d.exists():
        shutil.rmtree(d)
    env = {k: v for k, v in os.environ.items() if k not in ("TMFT_OUT", "TMFT_SAME_OUT")} | {"TMFT_SEQ_OUT": str(d), "CUDA_VISIBLE_DEVICES": "", "TMFT_LAYERS": "3"}
    z = subprocess.run([sys.executable, __file__, "cost", "--smoke", "cpu", "--expect-gpu", "none"], env=env, capture_output=True, text=True)
    f = d / "cost_none.json"
    if not f.exists():
        raise SystemExit(f"Q13: rc {z.returncode}\n{z.stdout[-1500:]}\n{z.stderr[-3000:]}")
    r = json.loads(f.read_text())
    control, draws = r["control, the next crop's codes"], r["nats a cell less probable than draws"]
    out = {"ok": z.returncode == 1 and r["failed"] == ["hours"] and not (d / "PLAN.json").exists(), "ctrl": not holds(control) and abs(draws["control, the most probable ones"]["standard errors"]) > DRAWN,
           "failed": r["failed"], "the next crop's codes": control, "draws": draws, "the pass names another code, %": {k: q["the pass names another code, %"] for k, q in r["every shape against one complete pass"].items()}}
    shutil.rmtree(d)
    return out


CHECKS = {"Q1,Q2": q1_q2, "Q3": q3, "Q4": q4, "Q5": q5, "Q6": q6, "Q7": q7, "Q8": q8, "Q9": q9, "Q12": q12, "Q13": q13, "Q10,Q11": q10_q11}


def cmd_gate(a) -> int:
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    f = OUT / "gate.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    if res.get("code_sha256") != CODE:
        res = {}
    for k in a.only.split("+") if a.only else CHECKS:
        t = time.time()
        r = CHECKS[k]()
        for q, x in zip(k.split(","), r if isinstance(r, tuple) else (r,)):
            res[q] = json.loads(json.dumps(x, default=lambda v: v.item()))
            print(q, json.dumps(res[q]), f"{time.time() - t:.0f} s", flush=True)
    import terramind_ft as TF
    left = [q for k in CHECKS for q in k.split(",") if not (res.get(q, {}).get("ok") is True and res[q].get("ctrl") is True)]
    OUT.mkdir(parents=True, exist_ok=True)
    TF.put(f, res | {"when": TF.now(), "code_sha256": CODE, "ok": not left})
    print("gate", "PASS" if not left else f"not passed: {', '.join(left)}")
    return 0 if not left else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("ref", "gate", "cost", "next", "train", "foreign", "predict", "write", "apart", "count", "read")}
    for n in ("cost", "train", "foreign", "predict", "apart"):
        p[n].add_argument("--expect-gpu", required=True)
    p["gate"].add_argument("--only", default="", help="Q3+Q4, ... (Q1,Q2 and Q10,Q11 go together)")
    p["train"].add_argument("--lr", type=float, required=True)
    p["train"].add_argument("--seed", type=int, choices=SEEDS, required=True)
    p["train"].add_argument("--die-after", type=int, default=0)
    p["write"].add_argument("--job", required=True)
    for n in ("foreign", "predict", "apart"):
        p[n].add_argument("--run", required=True)
    for n in ("predict", "apart"):
        p[n].add_argument("--save", choices=SAVES, required=True)
    for n in ("cost", "train", "foreign", "predict"):
        p[n].add_argument("--smoke", choices=("cpu", "gpu"))
    a = ap.parse_args()
    TAG[0] = "_".join([a.cmd] + [f"{v}" for k, v in vars(a).items() if k in ("lr", "seed", "run", "save") and v is not None])
    rc = {"ref": cmd_ref, "gate": cmd_gate, "cost": cmd_cost, "next": cmd_next, "train": cmd_train, "foreign": cmd_foreign, "predict": cmd_predict, "write": cmd_write, "apart": cmd_apart, "count": cmd_count, "read": cmd_read}[a.cmd](a)
    if rc == 0 and a.cmd != "write" and (OUT / "writing" / TAG[0]).exists():          # the command has its results: its batches are not needed again
        import shutil
        shutil.rmtree(OUT / "writing" / TAG[0])
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
