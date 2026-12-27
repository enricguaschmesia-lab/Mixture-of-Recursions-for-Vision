#!/usr/bin/env python
"""Paper C: does writing the three levels one after another make them agree on reBEN too? terramind_ft_sequence.py's question with two images (S2 and S1), 120-pixel
maps and 5 / 15 / 31 classes. Three arms, every weight of our pretrained decoder trained, one kind of card:

    seq   our 4,375 map codes one after another, L1, L2, L3: a code is named from the token before it, and so knows every code before
    code  the same codes, each named on its own by a linear layer on the last layer
    lin   three linear layers that name classes
The rule was written before this file (plan, Section 32). The training loop of seq and code is terramind_ft_codes.py's own function, that of lin terramind_ft.py's.
New here: two images before the maps, the maps at 120 pixels, how codes are written on a card that does not hang, the order of the runs, and what an epoch leaves behind:
the selection patches' most probable codes and, from their maps, how often the levels contradict each other where L3 is wrong.
terramind_ft_sequence_reben_read.py counts and reads the arms.

    ref                                       CPU, `.venv`  our repo's own dataset and model on a few patches, for R1 and R2
    gate    [--only R3+R4]                    CPU  R1-R8, R11, R12, R14, each with a control that must fail
    cost    --expect-gpu CARD                 the card's check: steps, half against full precision, codes against one complete pass, a stop, maps a second and their stored scores; the cuts
    next    --hours H                         CPU  the next step for the card with H hours left, or ALL, or why it stops
    train   --arm A --lr X --seed S --expect-gpu CARD       (--smoke gpu|cpu)
    open    --part pair|lin                   CPU  opens the test patches for a part whose runs are all finished and sound
    predict --run R --save score|loss --expect-gpu CARD     the test patches of an opened part; of lin also the selection patches (--smoke: a smoke run's selection patches)
    write   --folder F --expect-gpu CARD      what cost starts, to be stopped in the middle
R1 the training sequences are the ones our own dataset writes coarse to fine: rows, places, targets, both images (control: another order of the levels)
R2 the network gives our repo's own hidden states on the whole sequence; the three arms start from Section 19's network, and lin is Section 29's (controls: another patch's codes;
   the two images exchanged)
R3 the loss from the states by hand; a cell weighs as many pixels as are labelled in it once the labels are enlarged (control: every cell weighted alike)
R4 no code sees itself or a later one (control: an earlier one changes the scores)
R5 writing step by step gives the scores of one pass over the written sequence (control: another patch's states)
R6 a seed repeats the codes, they follow planted probabilities, a writing stopped in the middle gives the same ones, what fills a batch is not returned (controls: another seed;
   another batch's random numbers)
R7 codes become maps as in our own read: our own way's stored codes give its stored maps, the stored true codes the selection labels (controls: another palette; the next patch)
R8 the order of the runs, the rate, the cuts, the hours; test maps only for an opened part (controls: one run short; another margin)
R11 a run stopped after an epoch and resumed ends at the same weights and keeps its epochs; it saw Section 19's patches (control: another seed)
R12 the maps written for reading give the scores that the run itself read (control: another patch's image). R11's, R12's and R14's networks and R6's have the first three layers only
R14 the card's check in small on the processor: only its hours may fail (its own controls: the next patch's codes; the most probable sequences where drawn ones belong)
"""
import argparse
import functools
import hashlib
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
os.environ["TMFT_SAME_REBEN_OUT"] = os.environ.get("TMFT_SEQ_REBEN_OUT", str(BASE / "sequence_reben"))
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np                                                                    # noqa: E402
import terramind_ft_same_reben as SR                                                  # noqa: E402  (first: it sets every folder to this script's)
import terramind_ft_sequence as Q                                                     # noqa: E402

K, L, S, OUT = Q.K, Q.L, SR.S, SR.OUT
CODE = hashlib.sha256((hashlib.sha256(Path(__file__).read_bytes()).hexdigest() + Q.CODE + SR.CODE).encode()).hexdigest()
SITE = os.environ.get("TMFT_SITE")                                                    # on the cluster only: a folder with reben_hier/ (tok/, labels/, tree.json) and frozen/ (the map tokenizer)
LV, G, N, DRAWS, SAVES, SEEDS, FILE = K.LV, K.G, K.N, K.DRAWS, K.SAVES, (42, 43), Q.FILE
PAIR, RATES, LEVEL, NCLS, NATIVE = ("code", "seq"), (2e-5, 1e-4), 0.5, {1: 5, 2: 15, 3: 31}, 120      # LEVEL: two rates less far apart are level, and the first is taken
NAME = "ours_{}_lr{:g}_s{}"
BLOCK, IM, ONE = G + 2, 2, 15360 + 2                                                  # a block: start token, 196 codes, end token; two images; the rows of our table that an image block uses
IMAGES = IM * ONE                                                                     # behind them the codes' rows, the end token's, each level's start token's
EO, BO = IMAGES + N, {k: IMAGES + N + k for k in LV}
PLACES = (IM + len(LV)) * BLOCK                                                       # 990
READ = {k: slice(BLOCK * (IM + k - 1), BLOCK * (IM + k - 1) + G) for k in LV}         # a code is named from the token before it
FULL, CUT = S.DEPTH, int(os.environ.get("TMFT_LAYERS", 0))                            # CUT: the gate's smoke runs keep the first few layers only
ROWS, LIMIT, VAL, TEST, E = 1000, 12.0, 4000, 4000, 625                               # sequences written at once; hours in all; selection and test patches; steps an epoch
CHECKED = BASE / "codes" / "runs" / "ours_codes_lr0.0001_s42"                         # MM-5B's trained network that names codes: the card's check needs codes that depend on the image
FROZEN = "/data/enric/reports/a2_seg/step1/frozen"
GO = {"pair": "GO_TEST_pair", "lin": "GO_TEST_lin"}
STORED = {1: 99.34687327111549, 2: 98.70815776198789, 3: 98.74370923299002}           # mIoU of the selection patches' true maps, coded and read back on the GTX Titan X (reben_paths.py, gate G3)
K.S_NCLS = NCLS
LAST = {}                                                                             # the best codes of the last pass over the selection patches
PLAIN = {"sweep": K.sweep, "confusion": K.confusion, "scores": K.scores}              # terramind_ft_codes.py's own, before parts are swapped


# ------------------------------------------------------------------------------------------------- where things are
def here() -> None:
    """The cluster's folders, and no reduced-precision products on its card."""
    import torch
    import reben_tree as T
    import terramind_ft as TF
    import terramind_ft_reben as RB
    from eo.maps import frozen
    if SITE and not hasattr(TF, "rows_here"):
        home, there = str(T.DATA), str(Path(SITE) / "reben_hier")
        TF.rows_here, RB.TOK = TF.Rows, Path(there) / "tok"
        TF.Rows = lambda p: TF.rows_here(str(p).replace(home, there))                 # the labels' path is written out in the data class
        T.DATA, T.TREE, T.LAB = Path(there), Path(there) / "tree.json", Path(there) / "labels"
        S.N6, frozen.FROZEN = Path(os.environ["TMFT_BASE_WEIGHTS"]), Path(SITE) / "frozen"
        frozen.record = lambda arm: json.loads((frozen.FROZEN / frozen.ALL[arm] / "record.json").read_text().replace(FROZEN, str(frozen.FROZEN)))      # frozen.load hashes every file
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def draws_here():
    """terramind_ft_reben.py's patches and turns, read from this site's folder."""
    import terramind_ft_reben as RB

    class Draws(RB.Draws):
        def __init__(self, split: str, seed: int = 42):
            from eo.data import map_vocab as MV, reben_dataset as RD
            lay = MV.for_total(85680)
            self.ds = RD.RebenDataset(RD.RebenSpec(split=split, root=RB.TOK.parents[1], base_vocab=lay.base_vocab, map_layout=lay.name), seed=seed, batch=RB.TF.BATCH)
            self.epoch, self.rows = None, None
    return Draws


# ------------------------------------------------------------------------------------------------------- the network
def base_ids() -> list:
    """The base's id of every row of our table. The three maps share their codes and their end token."""
    from eo.data import map_vocab as MV
    from eo.data import reben_dataset as R
    block = functools.partial(MV.for_total(85680).map_block, R.ARM)
    b = [block(R.LEVEL_ROW[k], range(G)) for k in LV]                                 # start token, the codes 0 to 195, end token
    code, end = b[0][1], b[0][-1]
    if any(q[1:] != [*range(code, code + G), end] for q in b) or len({q[0] for q in b}) != 3 or block(R.LEVEL_ROW[3], range(N - G, N))[1:-1] != [*range(code + N - G, code + N)]:
        raise SystemExit("the levels' blocks are not what this arm expects")
    return [i for first, bo, eo in SR.rows() for i in (*range(first, first + 15360), bo, eo)] + [*range(code, code + N), end, *(q[0] for q in b)]


def shorter(m):
    """The gate's smoke runs: the first layers only."""
    if CUT:
        m.encoder.layers, S.DEPTH, S.TAKE = m.encoder.layers[:CUT], CUT, (CUT,) * 4
    return m


def network(arm: str, TF, seed: int, target: str = "codes", pretrained: bool = True):
    """Our decoder as Section 19 starts it, with a linear layer per level that names codes. The sequence's table also holds the rows that a map block uses, as the base has them."""
    import torch
    S.DEPTH = FULL
    m = TF.build("tokens", "upernet", LV, seed, pretrained)
    torch.manual_seed(seed)
    m.levels = torch.nn.ModuleDict({f"L{k}": L.linear()(N) for k in LV})
    if arm == "seq":
        new = torch.empty(N + 4, S.DIM).normal_(0.0, S.STD)
        if pretrained:
            from safetensors import safe_open
            with safe_open(S.N6 / "model.safetensors", "pt") as f:                    # its sha256 was checked when the encoder was loaded
                t = f.get_tensor(next(k for k in f.keys() if "embed_tokens" in k))
            new = t[base_ids()[IMAGES:]].clone()
        table = torch.nn.Embedding(IMAGES + N + 4, S.DIM)
        table.weight.data = torch.cat([m.encoder.embed_tokens.weight.data, new])
        m.encoder.embed_tokens = table
    return shorter(m)


def tokens(x):
    """(B, 5, 14, 14), the codes of S2, S1 and the three maps -> (B, 990) rows of our table."""
    import torch
    b = len(x)
    one = lambda v: x.new_full((b, 1), v)
    z = [q for i in range(IM) for q in (one(i * ONE + 15360), i * ONE + x[:, i].reshape(b, G), one(i * ONE + 15361))]
    for k in LV:
        z += [one(BO[k]), IMAGES + x[:, IM + k - 1].reshape(b, G), one(EO)]
    return torch.cat(z, 1)


def forward(m, x, source: str = "tokens") -> dict:
    """level -> (B, 196, DIM): the last layer's normed states from which its codes are named."""
    h = m.encoder.states(tokens(x))[-1]
    return {k: h[:, READ[k]] for k in LV}


stored = functools.lru_cache(None)(lambda tok: K.Codes(tok))


def with_maps(Data, tok: Path):
    """A patch's two images followed by its three stored maps' codes, turned alike."""
    class Both(Data):
        def image(self, view: int) -> np.ndarray:
            return np.concatenate([super().image(view), np.stack([stored(tok)([view], k).reshape(14, 14) for k in LV])])
    return Both


def swap(arm: str):
    """reBEN's loop as Section 19 ran it, with this arm's inputs, states and layers. Returns the loop's module."""
    import torch
    here()
    import terramind_ft_reben as RB
    S.DEPTH = FULL
    TF = SR.swap()
    RB.Draws, TF.PX.TOK, every = draws_here(), RB.TOK, TF.build
    if arm == "seq":
        TF.Data, TF.forward = with_maps(RB.Data, RB.TOK), forward
    if arm == "lin":                                                                  # terramind_ft_linear_reben.swap("ours")'s
        def build(source, decoder, levels=LV, seed=42, pretrained=True):
            m = every(source, "upernet", levels, seed, pretrained)
            torch.manual_seed(seed)
            m.levels = torch.nn.ModuleDict({f"L{k}": L.linear()(NCLS[k] + 1) for k in levels})
            return shorter(m)
        TF.build, TF.run_name = build, lambda a: NAME.format("lin", a.lr, a.seed) + ("_smoke" if a.smoke else "")
    return TF


# ---------------------------------------------------------------------------------------------------- codes and maps
def labelled(y):
    """(B, 120, 120) labels, 0 = unlabelled -> (B, 196): how many of a cell's 256 pixels are labelled, once the labels are enlarged to 224 as the maps were before they were coded."""
    import torch.nn.functional as F
    return F.interpolate((y > 0).float()[:, None], size=(224, 224), mode="nearest").reshape(len(y), 14, 16, 14, 16).sum((2, 4)).reshape(len(y), G)


class Maps:
    """The frozen map tokenizer: a level's codes (n, 196) -> its class maps (n, 120, 120), as our own way's codes were read (reben_root.decode_native). The unlabelled class is never drawn."""

    def __init__(self, dev: str, batch: int = 0):
        import reben_root as RT
        import terramind_ft_reben as RB
        from eo.maps import frozen
        tree = RB.tree()
        self.tok, self.dev = frozen.load(RT.ARM, dev), dev
        self.batch, self.assign = batch or self.tok.batch, {k: RT.assign(tree, f"L{k}") for k in LV}

    def __call__(self, codes, k: int):
        import torch
        from eo.maps import decode as D
        from eo.maps.tokenizers import run_fixed
        x, out = torch.as_tensor(codes).to(self.dev).long().reshape(-1, 14, 14), []
        for i in range(0, len(x), 64):
            y = run_fixed(self.tok.decode, x[i:i + 64], self.batch)
            out.append(D.apply_rule(D.to_native(D.logit_scores(y, self.assign[k]), NATIVE), 0, self.tok.frozen["rule"], self.tok.output).to(torch.uint8))
        return torch.cat(out)

    def vote(self, codes, k: int):
        """(n, draws, 196) -> (n, 120, 120): each pixel's most frequent class over the draws' maps."""
        import torch
        return torch.cat([K.majority(self(c, k).view(len(c), -1, NATIVE, NATIVE), NCLS[k]) for c in codes.split(8)])

    def codes(self, maps, k: int):
        """Class maps (n, 120, 120) -> their codes (n, 196), as the stored ones were made (reben_root.encode_views)."""
        import torch
        from eo.maps import palette as P
        from eo.maps.tokenizers import run_fixed
        return torch.cat([run_fixed(self.tok.encode, P.render(q.to(self.dev), self.assign[k], self.tok.input_size, P.UNIVERSAL), self.batch).reshape(len(q), G) for q in torch.as_tensor(maps).split(64)])


# --------------------------------------------------------------------------------------------------------- the writing
class Stored(Q.Stored):
    """terramind_ft_sequence.py's, with room for five blocks."""

    def __init__(self, *a):
        keep, Q.BLOCK = Q.BLOCK, -(-PLACES // 4)                                      # it keeps 4 * BLOCK places: 992 here
        try:
            super().__init__(*a)
        finally:
            Q.BLOCK = keep


def write(m, image, draws: int = 0, seed: int = 0, look=None, sign=None):
    """image (B, 2, 14, 14) -> (B, 1 + draws, 3, 196) codes, one after another, L1 to L3: first the sequence of most probable codes, then drawn ones. terramind_ft_sequence.write
    with two images. look(level, cell, scores) sees every step (R5). sign() is called when a level is written."""
    import torch
    import torch.nn.functional as F
    b, w, dev = len(image), 1 + draws, image.device
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    with torch.no_grad():
        one = lambda v, n=b: torch.full((n, 1), v, device=dev)
        ids = torch.cat([q for i in range(IM) for q in (one(i * ONE + 15360), i * ONE + image[:, i].reshape(b, G), one(i * ONE + 15361))] + [one(BO[1])], 1)
        st = Stored(m.encoder, b * w, dtype, dev)
        h = st.start(ids, w).repeat_interleave(w, 0)
        g, fine, out = torch.Generator(dev).manual_seed(seed), torch.ones((), dtype=torch.bool, device=dev), []
        for k in LV:
            (weight, bias), codes = Q.last_layer(m, k, dtype), []
            for i in range(G):
                q = F.linear(h.to(dtype), weight, bias).float()
                fine &= torch.isfinite(q).all()
                if look:
                    look(k, i, q)
                c = q.argmax(-1).view(b, w)
                if draws:
                    c[:, 1:] = Q.draw_one(q.view(b, w, N)[:, 1:].reshape(-1, N).softmax(-1), g).view(b, draws)
                codes.append(c)
                if k < 3 or i < G - 1:
                    h = st(IMAGES + c.view(-1, 1))
            if k < 3:
                st(one(EO, b * w))
                h = st(one(BO[k + 1], b * w))
            out.append(torch.stack(codes, -1))
            if not bool(fine):
                raise SystemExit("non-finite scores while writing")
            if sign:
                sign()
    return torch.stack(out, 2)


def written(m, image, draws: int = 0, seed: int = 0, rows: int = ROWS, keep: Path = None, sign=None):
    """write() over any number of patches, `rows` sequences at once. The last batch of several is filled up with the first patches, whose codes are thrown away: so every batch has one
    shape, and its random numbers depend on the seed and on its first patch alone. `keep`: a folder where every finished batch is left, and found again after a stop."""
    import torch
    n, out = max(1, rows // (1 + draws)), []
    for i in range(0, len(image), n):
        f = keep / f"{i}.npy" if keep else None
        if f is None or not f.exists():
            at = torch.arange(i, i + n if i else min(n, len(image)), device=image.device) % len(image)
            c = write(m, image[at], draws, Q.batch_seed(seed, i), sign=sign and functools.partial(sign, i))[:len(image) - i]
            if f is not None:
                np.save(keep / "part.npy", c.cpu().numpy().astype(np.uint16))
                os.replace(keep / "part.npy", f)
        out.append(c if f is None else torch.from_numpy(np.load(f).astype(np.int64)).to(image.device))
    return torch.cat(out)


# ------------------------------------------------------------------------------------------------- the loop's own parts
def sweep_seq(TF, m, D, views, images, dev: str, bs: int, seed: int, vote: bool = False, codes=None) -> dict:
    """What terramind_ft_codes.py's loop asks of a pass without training. The loss: every code with the stored codes before it, as in training. The best codes: written one after
    another from the two images alone."""
    import torch
    m.eval()
    s, n, img, ys = dict.fromkeys(LV, 0.0), 0.0, [], []
    with torch.no_grad():
        for i, (x, y) in enumerate(D.batches(views, images, bs=bs)):
            x, y = x.to(dev), y.to(dev)
            img.append(x[:, :IM])
            ys.append(y)
            if images is None:
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                    o = Q.scores(m, forward(m, x))
                if not all(bool(torch.isfinite(q).all()) for q in o.values()):
                    raise SystemExit("non-finite scores")
                b, w = views[i * bs:(i + 1) * bs], labelled(y)
                n += float(w.sum())
                for k, v in K.code_loss(o, {k: torch.from_numpy(codes(b, k)).to(dev) for k in LV}, w).items():
                    s[k] += float(v)
    c = written(m, torch.cat(img))[:, 0]
    return {"best": {k: c[:, j] for j, k in enumerate(LV)}, "loss": {f"L{k}": v / n if n else math.nan for k, v in s.items()}, "y": torch.cat(ys)}


def sweep(arm: str):
    """The pass over the selection patches, for either arm. Its best codes are left in LAST. The loop also asks for a vote: the best codes stand in, and cmd_train takes it out again."""
    def one(TF, m, D, views, images, dev, bs, seed, vote=False, codes=None, many=False) -> dict:
        r = (PLAIN["sweep"] if arm == "code" else sweep_seq)(TF, m, D, views, images, dev, bs, seed, False, codes)
        LAST.clear()
        LAST.update(r["best"])
        return r | ({"vote": {k: v[:, None] for k, v in r["best"].items()}} if vote else {})
    return one


def counted(maps, y, par: dict) -> list:
    """The three levels' maps against L3 labels, (n, 120, 120) each: labelled pixels, a level wrong, contradicting among those, L3 wrong, contradicting among those."""
    out = np.zeros(5, np.int64)
    for i in range(0, len(y), 500):
        (a, b, c), t = (q[i:i + 500].long() for q in maps), y[i:i + 500].long()
        on = t > 0
        w3 = on & (c != t)
        some, bad = w3 | on & ((a != par[1][t]) | (b != par[2][t])), (a != par[1][c]) | (b != par[2][c])
        out += [int(q.sum()) for q in (on, some, some & bad, w3, w3 & bad)]
    return out.tolist()


def keeping(rd: Path):
    """terramind_ft_codes.confusion, which the loop asks for L1, L2 and L3 in turn whenever it scores the selection patches. This one also leaves a file each time: the codes behind the
    maps, the three confusions and `counted`. An epoch's file is known by its confusions, whose scores the run records."""
    held, d = {}, rd / "epochs"

    def confusion(p, y, par: dict, k: int) -> np.ndarray:
        held[k] = p, PLAIN["confusion"](p, y, par, k)
        if k == 3:
            d.mkdir(exist_ok=True)
            np.savez_compressed(d / "part.npz", counts=counted([held[j][0] for j in LV], y, par), **{f"cm{j}": held[j][1] for j in LV}, **{f"L{j}": LAST[j].cpu().numpy().astype(np.uint16) for j in LV})
            os.replace(d / "part.npz", d / f"{len(list(d.glob('[0-9]*.npz'))):03d}.npz")
        return held[k][1]
    return confusion


# ----------------------------------------------------------------------------------------------------------- the runs
def gated() -> None:
    g = json.loads((OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE) or CUT:
        raise SystemExit("the checks have not passed on this version")


def record(arm: str, lr: float, s: int):
    """A finished run's record, or None. A run whose own controls failed stops everything."""
    p = OUT / "runs" / NAME.format(arm, lr, s) / "done.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    if not d["diverged"] and not (d["reread_ok"] and d["wrong_image_ok"] and d["top_ok"]):
        raise SystemExit(f"STOP {d['run']}: its saved weights or its wrong-image control failed")
    return d


def top(d: dict):
    """The best codes' score on the selection patches at the best-scoring save, the mean over the levels; None for a run that came apart."""
    return None if d["diverged"] else float(np.mean(list(d["miou"][str(d["top"])].values())))


def better(scores: dict, margin: float = LEVEL):
    """rate -> score: the better rate, and the first one if it is less than the margin behind. A rate without a score is lost. None if both are."""
    q = {r: v for r, v in scores.items() if v is not None}
    return None if not q else next((r for r in q if q[r] > max(q.values()) - margin), None)


def rule(tops: dict, plan: dict, margin: float = LEVEL) -> dict:
    """tops: (arm, rate, seed) -> top() of the finished runs; plan: what the card's check left in, `rates` to look at and whether the linear layers run.
    The next run; or the rate, what each arm alone would have chosen, and every run that is read."""
    rates = plan["rates"]
    for r, arm in itertools.product(rates, PAIR):
        if (arm, r, 42) not in tops:
            return {"run": (arm, r, 42)}
    of = lambda arm: {r: tops[arm, r, 42] for r in rates}
    both = {r: None if None in (x := [of(a)[r] for a in PAIR]) else float(np.mean(x)) for r in rates}      # a run that came apart loses its rate for both arms
    rate = better(both, margin)
    if rate is None:
        return {"stop": "no rate is left at which both arms held together"}
    for s, arm in itertools.product(SEEDS[1:], PAIR):
        if (arm, rate, s) not in tops:
            return {"run": (arm, rate, s)}
        if tops[arm, rate, s] is None:
            return {"stop": f"{NAME.format(arm, rate, s)} came apart"}
    out = {"rate": rate, "means": both, "alone": {a: better(of(a), margin) for a in PAIR}, "tops": {a: of(a) for a in PAIR}, "pair": [NAME.format(a, rate, s) for a in PAIR for s in SEEDS]}
    if plan["lin"]:
        for s in SEEDS:
            if ("lin", RATES[0], s) not in tops:
                return out | {"run": ("lin", RATES[0], s)}
        if any(tops["lin", RATES[0], s] is None for s in SEEDS):
            return out | {"stop": "a run of the linear layers came apart"}
        out["lin"] = [NAME.format("lin", RATES[0], s) for s in SEEDS]
    return out


def plan() -> dict:
    f = OUT / "PLAN.json"
    if not f.exists() or (p := json.loads(f.read_text()))["code_sha256"] != CODE:
        raise SystemExit("the card's check has not passed on this version")
    return p


def state() -> dict:
    d = {(a, r, s): record(a, r, s) for a, r, s in itertools.product((*PAIR, "lin"), RATES, SEEDS)}
    return rule({k: top(v) for k, v in d.items() if v}, plan())


def maps_left(runs: list, splits=("test",)) -> list:
    return [f"predict --run {n} --save {v}" for v in SAVES for n in runs if not all((OUT / "runs" / n / f"maps_{q}_{v}" / "metadata.json").exists() for q in splits)]


def ahead(arm: str, lr: float, s: int) -> float:
    """How much of a run is still to do. One that was stopped goes on after its last epoch; each epoch of the pair's arms left a file, and the last one may have to be done again."""
    d = OUT / "runs" / NAME.format(arm, lr, s)
    return 0.0 if (d / "done.json").exists() else 1 - max(0, len(list((d / "epochs").glob("[0-9]*.npz"))) - 1) / (SR.FULL + SR.DECAY)


def pair_needs(p: dict, r: dict) -> float:
    """Minutes that the pair still needs up to its test maps: what is left of its runs at every rate with seed 42 and at the chosen one, or either of them, with seed 43."""
    t, rate = p["minutes"], r.get("rate")
    at = lambda a, s: min(ahead(a, q, s) for q in ((rate,) if rate else p["rates"]))
    return sum(t[f"train {a}"] * (sum(ahead(a, q, 42) for q in p["rates"]) + sum(at(a, s) for s in SEEDS[1:])) + len(SAVES) * len(SEEDS) * t[f"predict {a}"] for a in PAIR)


def steps(hours: float) -> list:
    """What is left for the card, in order: the pair's runs and test maps, then the linear layers'. A run starts only if all that its part still needs, test maps included, fits into the hours left."""
    if not (OUT / "PLAN.json").exists():
        return ["cost"]
    r, t = state(), plan()["minutes"]
    if "pair" not in r:
        need = 0 if "stop" in r else pair_needs(plan(), r)
        return [f"STOP {r['stop']}"] if "stop" in r else ["train --arm {} --lr {:g} --seed {}".format(*r["run"])] if need <= 60 * hours else [f"NO TIME: the arms with codes need {need / 60:.1f} hours"]
    left = maps_left(r["pair"])
    if left and not (OUT / GO["pair"]).exists():
        return ["open --part pair", *left]
    if left or not plan()["lin"]:
        return left
    if "stop" in r:
        return [f"STOP {r['stop']}"]
    if "run" in r:
        need = sum(t["train lin"] for s in SEEDS if record("lin", RATES[0], s) is None) + 4 * t["predict lin"]
        return ["train --arm {} --lr {:g} --seed {}".format(*r["run"])] if need <= 60 * hours else [f"NO TIME: the linear layers need {need / 60:.1f} hours"]
    left = maps_left(r["lin"], ("test", "val"))
    return ["open --part lin", *left] if left and not (OUT / GO["lin"]).exists() else left


def cmd_next(a) -> int:
    gated()
    print((steps(a.hours) or ["ALL"])[0])
    return 0


def cmd_train(a) -> int:
    """terramind_ft_codes.py's loop with this arm's parts in it; the linear layers in terramind_ft.py's."""
    if not a.smoke:
        gated()
        r = state()
        if (a.arm, a.lr, a.seed) != tuple(r.get("run", ())) and not (OUT / "runs" / NAME.format(a.arm, a.lr, a.seed)).exists():
            raise SystemExit(f"not the rule's next run: {r}")
    if a.arm == "lin":
        return swap("lin").cmd_train(argparse.Namespace(cmd="train", way="all", decoder="linear", lr=a.lr, schedule="fixed", full=SR.FULL, decay=SR.DECAY, seed=a.seed, input="tokens", levels=[1, 2, 3],
                                                        checkpoint=False, smoke=a.smoke, repeat=False, die_after=a.die_after, expect_gpu=a.expect_gpu, net="ours", start="linear", added_by=CODE))
    name = NAME.format(a.arm, a.lr, a.seed) + ("_smoke" if a.smoke else "")
    K.OUT, K.NAME, K.CODE = OUT, NAME.format(a.arm, a.lr, a.seed), CODE
    K.network, K.sweep, K.labelled, K.Maps, K.confusion = functools.partial(network, a.arm), sweep(a.arm), labelled, Maps, keeping(OUT / "runs" / name)
    K.scores = Q.scores if a.arm == "seq" else PLAIN["scores"]
    K.gated, K.state, L.swap = lambda: None, lambda: {"run": (a.lr, a.seed)}, lambda *_: swap(a.arm)
    rc = K.cmd_train(argparse.Namespace(lr=a.lr, seed=a.seed, smoke=a.smoke, die_after=a.die_after, expect_gpu=a.expect_gpu, target="codes"))
    f = OUT / "runs" / name / "done.json"
    if rc == 0 and f.exists() and "note" not in (d := json.loads(f.read_text())):     # the loop's "vote" held the best codes' map: no vote was drawn
        d.pop("vote", None)
        for q in ("best_reread", "top_reread"):
            d.get(q, {}).pop("vote", None)
        import terramind_ft as TF
        TF.put(f, d | {"note": f"the scores are the best codes'{', one after another' if a.arm == 'seq' else ''}; no vote on the selection patches", "arm": a.arm, "loop": Q.O_CODE["code"]})
    return rc


# ------------------------------------------------------------------------------------------------------- the test maps
def cmd_open(a) -> int:
    """Opens the test patches for a part of the arm, once all of its runs are finished and sound."""
    gated()
    r = state()
    if a.part not in r:
        raise SystemExit(f"the test patches stay shut: {r}")
    import terramind_ft as TF
    TF.put(OUT / GO[a.part], {"when": TF.now(), "runs": r[a.part], "code_sha256": CODE})
    print("opened for", ", ".join(r[a.part]))
    return 0


def allowed(run: str) -> str:
    """The part that a run belongs to, if its test patches are open."""
    for part, f in GO.items():
        if (OUT / f).exists() and run in (z := json.loads((OUT / f).read_text()))["runs"] and z["code_sha256"] == CODE:
            return part
    raise SystemExit("test maps are written only for the runs of a part that is finished and open")


def opened(run: str, save: str, dev: str) -> tuple:
    """A run's network at one of its saves, ready to answer; its arm and its record."""
    import torch
    arm, rd = run.split("_")[1], OUT / "runs" / run
    TF, d = swap(arm), json.loads((rd / "done.json").read_text())
    f = rd / d[f"{FILE[save]}_file"]
    if TF.sha(f) != d[f"{FILE[save]}_sha256"]:
        raise SystemExit("the saved weights are not the run's")
    m = TF.build("tokens", "linear", LV, d["cfg"]["seed"], False) if arm == "lin" else network(arm, TF, d["cfg"]["seed"], pretrained=False)
    m.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    return arm, TF, m.to(dev).eval(), d


def views_of(D, split: str, small: bool) -> np.ndarray:
    v = np.sort(D.v.view[D.v.split == split].to_numpy())
    return v[::K.TINY] if small else v


def named(m, TF, img, seed: int, vote: bool) -> tuple:
    """The code arm: (n, 3, 196) best codes, and with `vote` (n, 8, 3, 196) drawn ones, every cell and level apart (terramind_ft_codes.drawn)."""
    import torch
    best, eight = [], []
    with torch.no_grad():
        for i in range(0, len(img), 32):
            with torch.autocast("cuda", dtype=torch.float16, enabled=img.is_cuda):
                o = PLAIN["scores"](m, TF.forward(m, img[i:i + 32], "tokens"))
            if not all(bool(torch.isfinite(q).all()) for q in o.values()):
                raise SystemExit("non-finite scores")
            best.append(torch.stack([o[k].float().argmax(1) for k in LV], 1))
            if vote:
                eight.append(torch.stack([K.drawn(o[k], k, i // 32, seed) for k in LV], 2))
    return torch.cat(best), torch.cat(eight) if vote else None


def classes(m, TF, img, par: dict) -> tuple:
    """The linear layers: each level's best classes, {level: (n, 120, 120)}, and the L3 map of the best path of the tree. Class 0, unlabelled, is never an answer (terramind_ft_read.cmd_predict)."""
    import torch
    best, path = {k: [] for k in LV}, []
    with torch.no_grad():
        for i in range(0, len(img), 32):
            with torch.autocast("cuda", dtype=torch.float16, enabled=img.is_cuda):
                o = TF.heads(m, TF.forward(m, img[i:i + 32], "tokens"))
            if not all(bool(torch.isfinite(q).all()) for q in o.values()):
                raise SystemExit("non-finite scores")
            p = {k: o[f"L{k}"].float()[:, 1:].softmax(1) for k in LV}
            for k in LV:
                best[k].append((p[k].argmax(1) + 1).to(torch.uint8))
            lp = {k: q.clamp_min(1e-12).log() for k, q in p.items()}
            path.append(((lp[3] + lp[2][:, par[2][1:] - 1] + lp[1][:, par[1][1:] - 1]).argmax(1) + 1).to(torch.uint8))
    return {k: torch.cat(v) for k, v in best.items()}, torch.cat(path)


def cmd_predict(a) -> int:
    """The maps that the read needs, from the images alone. seq: the best codes, 8 drawn sequences, the best codes from another patch's image. code: the same, every code drawn on its own.
    lin: the best classes, the tree's best path, another patch's image, and the best classes once they have been coded and read back; all of it on the selection patches too."""
    import torch
    import terramind_ft_read_reben as RR
    R, dev = RR.RP, "cpu" if a.smoke == "cpu" else "cuda"
    if not a.smoke:
        gated()
        allowed(a.run)
    arm, TF, m, d = opened(a.run, a.save, dev)
    gpu = "cpu" if dev == "cpu" else TF.PX.card(a.expect_gpu)
    par = {k: torch.from_numpy(q.astype(np.int64)).to(dev) for k, q in TF.parents().items()}
    draw, seed = Maps(dev, 2 if dev == "cpu" else 0), d["cfg"]["seed"] + (50 if a.save == "loss" else 0)
    for split in ("val",) if a.smoke else ("test", "val") if arm == "lin" else ("test",):
        out, t0 = OUT / "runs" / a.run / f"maps_{split}_{a.save}", time.time()
        if (out / "metadata.json").exists():
            continue
        (out / "parts").mkdir(parents=True, exist_ok=True)
        D = RR.Data("tokens") if split == "test" else TF.Data("tokens")
        v = views_of(D, split, bool(a.smoke))
        img = torch.from_numpy(np.stack([D.image(x) for x in v]))[:, :IM].to(dev)     # the two images alone: no label comes near this step
        far = torch.from_numpy(R.derangement(len(v), 0)).to(dev)
        put = lambda name, q: Q.pack(out / f"{name}.npz", q.cpu().numpy())
        if arm == "lin":
            best, path = classes(m, TF, img, par)
            wrong, _ = classes(m, TF, img[far], par)
            put("path_L3", path)
            for k in LV:
                put(f"best_L{k}", best[k]), put(f"wrong_L{k}", wrong[k]), put(f"round_L{k}", draw(draw.codes(best[k], k), k))
        else:
            if arm == "seq":
                key = {"weights": d[f"{FILE[a.save]}_sha256"], "code": CODE, "views": hashlib.sha256(v.astype(np.int64).tobytes()).hexdigest()}
                f = out / "parts" / "key.json"
                if f.exists() and json.loads(f.read_text()) != key:
                    raise SystemExit("the finished batches in this folder are another run's or version's")
                f.write_text(json.dumps(key))
                for q in ("own", "wrong"):
                    (out / "parts" / q).mkdir(exist_ok=True)
                rows = 18 if a.smoke else ROWS
                c = written(m, img, DRAWS, seed, rows, out / "parts" / "own")
                best, drawn, wrong = c[:, 0], c[:, 1:], written(m, img[far], 0, 0, rows, out / "parts" / "wrong")[:, 0]
            else:
                (best, drawn), (wrong, _) = named(m, TF, img, seed, True), named(m, TF, img[far], 0, False)
            np.savez_compressed(out / "codes.npz", views=v, **{q: x.cpu().numpy().astype(np.uint16) for q, x in (("best", best), ("drawn", drawn), ("wrong", wrong))})
            for j, k in enumerate(LV):
                put(f"best_L{k}", draw(best[:, j], k)), put(f"wrong_L{k}", draw(wrong[:, j], k))
                put(f"drawn_L{k}", torch.cat([draw(q[:, :, j], k).view(len(q), DRAWS, NATIVE, NATIVE).cpu() for q in drawn.split(64)]))
        TF.put(out / "metadata.json", {"when": TF.now(), "gpu": gpu, "run": a.run, "arm": arm, "save": a.save, "split": split, "n": len(v), "seconds": round(time.time() - t0), "weights_sha256": d[f"{FILE[a.save]}_sha256"],
                                       "code_sha256": CODE, "views_sha256": hashlib.sha256(v.astype(np.int64).tobytes()).hexdigest(), "maps_sha256": {p.name: TF.sha(p) for p in sorted(out.glob("*.npz"))}})
        print(f"{a.run}, {a.save}, {split}: {len(v)} patches in {time.time() - t0:.0f} s", flush=True)
    return 0


def epochs(run: str) -> dict:
    """epoch -> `counted` of its most probable codes' maps on the selection patches. A file belongs to the epoch whose recorded scores its confusions give."""
    import terramind_ft as TF
    rd, out = OUT / "runs" / run, {}
    want = {int(e): q for e, q in json.loads((rd / "done.json").read_text())["miou"].items()}
    for f in sorted((rd / "epochs").glob("[0-9]*.npz")):
        z = np.load(f)
        s = {f"L{k}": TF.score(z[f"cm{k}"]) for k in LV}
        e = next((e for e, q in sorted(want.items()) if e not in out and q == s), None)
        if e is not None:
            out[e] = z["counts"]
    if set(out) != set(want):
        raise SystemExit(f"{run}: no file for the epochs {sorted(set(want) - set(out))}")
    return out


# --------------------------------------------------------------------------------------------------- the card's check
def one_pass(m, x, codes):
    """Codes written one after another, (B, 3, 196): the scores of one complete pass behind them, as in training. 32 patches and a level at a time: scores (b, N, 196), codes (b, 1, 196)."""
    import torch
    for i in range(0, len(x), 32):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            s = Q.scores(m, forward(m, torch.cat([x[i:i + 32, :IM], codes[i:i + 32].reshape(-1, 3, 14, 14)], 1)))
        for k in LV:
            yield s[k].float(), codes[i:i + 32, k - 1][:, None]


def beside_pass(m, x, codes) -> dict:
    """The most probable codes against that pass: where does it name another code, and how close are the two there? (terramind_ft_sequence.beside_pass)"""
    import torch
    other, off = 0, []
    for q, c in one_pass(m, x, codes):
        best, at = q.max(1, keepdim=True)
        other += int((at != c).sum())
        off.append((best - q.gather(1, c)).flatten())
    off = torch.cat(off)
    return {"cells": off.numel(), "the pass names another code, %": 100 * other / off.numel(), "further than NEAR behind its best, %": 100 * float((off > Q.NEAR).sum()) / off.numel(), "furthest, nats": float(off.max())}


def surprise(m, x, codes) -> dict:
    """Drawn codes against that pass: by how many nats a cell are they less probable than draws are on average, and how many standard errors is that? (terramind_ft_sequence.surprise)"""
    import torch
    d = []
    for q, c in one_pass(m, x, codes):
        p = q.log_softmax(1)
        d.append((-p.gather(1, c)[:, 0] + (p.exp() * p).sum(1)).flatten())
    d = torch.cat(d)
    return {"nats a cell": float(d.mean()), "standard errors": float(d.mean() / d.std() * len(d) ** 0.5), "cells": len(d)}


def trained(TF):
    """MM-5B's trained network that names codes (Section 24, seed 42, its best-scoring save) in this arm's place: its codes depend on the image, which those of a network at its start
    hardly do. The rows it never trained, S1's and the maps', are the base's."""
    import torch
    d, m, key = json.loads((CHECKED / "done.json").read_text()), network("seq", TF, 42), "encoder.embed_tokens.weight"
    if TF.sha(CHECKED / d["top_file"]) != d["top_sha256"]:
        raise SystemExit("the save is not the one its run wrote")
    w, table = torch.load(CHECKED / d["top_file"], map_location="cpu", weights_only=True), m.state_dict()[key].clone()
    table[:len(w[key])] = w[key]                                                      # S2's codes, start token and end token
    m.load_state_dict({k: q for k, q in w.items() if k in m.state_dict()} | {key: table})
    return m


def minutes(t: dict) -> dict:
    """What a run and a set of maps takes, from the card's speeds: seconds a step, a pass over the selection patches, a save and a start; sequences and maps a second."""
    ep, out = SR.FULL + SR.DECAY, {}
    for a in (*PAIR, "lin"):
        look, maps = t["pass"][a] + (VAL / t["sequences"] if a == "seq" else 0), 0 if a == "lin" else 3 * VAL / t["maps"]
        out[f"train {a}"] = (ep * (E * t["step"][a] + look + maps + t["save"]) + 2 * (2 * look + 3 * maps) + t["start"]) / 60      # at the end both saves: read again (twice into maps), and with another patch's image
        test = 2 * t["pass"][a] * TEST / VAL
        out[f"predict {a}"] = (t["start"] + (2 * (test + 3 * TEST * (1 / t["maps"] + 1 / t["coded"]) + 10 * TEST / t["packed"]) if a == "lin" else
                                             test * (a == "code") + (TEST * (2 + DRAWS) / t["sequences"] if a == "seq" else 0) + 3 * TEST * (2 + DRAWS) * (1 / t["maps"] + 1 / t["packed"]))) / 60
    return out


def hours(m: dict, rates: int, lin: bool) -> float:
    return sum((len(SEEDS) - 1 + rates) * m[f"train {a}"] + len(SAVES) * len(SEEDS) * m[f"predict {a}"] for a in PAIR) / 60 + lin * len(SEEDS) * (m["train lin"] + len(SAVES) * m["predict lin"]) / 60


def cuts(t: dict, spent: float) -> dict:
    """What fits into the hours, `spent` of them gone: everything; without the linear layers; without the second rate either. Never a seed."""
    m = minutes(t)
    for cut, rates, lin in (("nothing", RATES, True), ("the linear layers", RATES, False), ("the linear layers and the second rate", RATES[:1], False)):
        h = hours(m, len(rates), lin) + spent
        if h <= LIMIT:
            break
    return {"cut": cut, "rates": list(rates), "lin": lin, "hours": h, "fits": h <= LIMIT, "minutes": m, "with everything": hours(m, 2, True) + spent, "speeds": t, "code_sha256": CODE}


def cmd_write(a) -> int:
    """The card's check starts this in a process of its own: a writing that ends for good in the middle of its batch `stop`, or goes on after one that did."""
    import torch
    f, dev = Path(a.folder), "cpu" if a.expect_gpu == "none" else "cuda"
    z, TF, seen = np.load(f / "ask.npz"), swap("seq"), []
    if dev == "cuda":
        TF.PX.card(a.expect_gpu)
    m = network("seq", TF, 42, pretrained=False)
    m.load_state_dict(torch.load(f / "net.pt", map_location="cpu", weights_only=True))

    def sign(i: int) -> None:
        seen.append(i)
        if seen.count(a.stop) == 2:
            os._exit(9)
    np.save(f / "codes.npy", written(m.to(dev).eval(), torch.from_numpy(z["images"]).to(dev), int(z["draws"]), int(z["seed"]), int(z["rows"]), f / "parts", sign).cpu().numpy())
    return 0


def cmd_cost(a) -> int:
    """The arm's first step on the card; if it fails, the arm waits. Per arm 20 training steps and passes without training. Then sequences: half against full precision; a writing that is
    stopped in the middle and started again must give the same codes; on a trained network, for both shapes the arm asks of the card, the most probable sequences against one complete pass
    (control: the next patch's codes) and drawn ones against its probabilities (control: the most probable ones). Maps a second, both ways, and the selection
    patches' true maps read back to their stored scores (control: the next patch's labels). No network is scored. Writes the plan."""
    import torch
    t0, small_ = time.time(), a.smoke == "cpu"                                        # small_: R14, the same lines on the processor
    dev, n, bs, rows, few = ("cpu", 2, 2, 2, 4) if small_ else ("cuda", 20, 32, ROWS, 512)
    clock = lambda: (small_ or torch.cuda.synchronize(), time.time())[1]
    half = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=not small_)
    say = lambda **kw: print(json.dumps(kw), flush=True)
    t, peak, loss, skipped, tmp = {"step": {}, "pass": {}}, {}, {}, {}, OUT / "cost_work"
    if tmp.exists():
        shutil.rmtree(tmp)                                                            # an earlier attempt's own files
    (tmp / "parts").mkdir(parents=True)
    for arm in ("lin", "code", "seq"):                                                # the sequence last: its network stays for what follows
        TF = swap(arm)
        gpu = "cpu" if small_ else TF.PX.card(a.expect_gpu)
        D, C, par = TF.Data("tokens"), stored(TF.PX.TOK), {k: torch.from_numpy(q.astype(np.int64)).to(dev) for k, q in TF.parents().items()}
        v = np.sort(D.v.view[D.v.split == "train"].to_numpy())[::37][:max(n * bs, 2 * rows, few)]
        m = (TF.build("tokens", "linear", LV, 42) if arm == "lin" else network(arm, TF, 42)).to(dev).train()
        opt, sc, took, loss[arm], skipped[arm] = torch.optim.AdamW(m.parameters(), lr=2e-5, weight_decay=TF.WD), torch.amp.GradScaler("cuda", enabled=not small_), [], [], 0
        answer = lambda x: TF.heads(m, TF.forward(m, x, "tokens")) if arm == "lin" else (Q.scores if arm == "seq" else PLAIN["scores"])(m, TF.forward(m, x, "tokens"))
        for i, (x, y) in enumerate(D.batches(v[:n * bs], bs=bs)):
            s = clock()
            x, y = x.to(dev), y.to(dev).long()
            with half():
                o = answer(x)
            if arm == "lin":
                q = sum(torch.nn.functional.cross_entropy(z.float(), par[int(k[1])][y], ignore_index=0) for k, z in o.items()) / 3
            else:
                w = labelled(y)
                q = sum(K.code_loss(o, {k: torch.from_numpy(C(v[i * bs:(i + 1) * bs], k)).to(dev) for k in LV}, w).values()) / (3 * w.sum())
            opt.zero_grad(set_to_none=True)
            sc.scale(q).backward()
            sc.unscale_(opt)
            skipped[arm] += not math.isfinite(float(torch.nn.utils.clip_grad_norm_(m.parameters(), TF.CLIP)))
            sc.step(opt), sc.update()
            loss[arm].append(float(q.detach()))
            took.append(clock() - s)
        t["step"][arm] = float(np.median(took[n // 4:]))
        x = torch.cat([b for b, _ in D.batches(v[:max(few, 2 * rows if arm == "seq" else 0)], bs=bs)]).to(dev)
        m.eval()
        with torch.no_grad(), half():
            answer(x[:bs])
            s = clock()
            for i in range(0, few, bs):
                {k: q.float().argmax(1) for k, q in answer(x[i:i + bs]).items()}
            t["pass"][arm] = (clock() - s) * VAL / few
        s = clock()
        torch.save({"model": m.state_dict(), "opt": opt.state_dict()}, tmp / "last.pt"), torch.save(m.state_dict(), tmp / "best.pt")
        t["save"], peak[f"training, {arm}"] = clock() - s, 0.0 if small_ else torch.cuda.max_memory_reserved() / 2 ** 30
        say(arm=arm, seconds_a_step=t["step"][arm], a_pass=t["pass"][arm], a_save=t["save"], steps_skipped=skipped[arm], peak_GB=peak[f"training, {arm}"], loss=[loss[arm][0], loss[arm][-1]])
        o = q = None
        if arm != "seq":
            m = opt = None
            small_ or torch.cuda.empty_cache()
    err = lambda p, q: float((p.float() - q.float()).norm() / p.float().norm())
    with torch.no_grad():
        full = {k: h.clone() for k, h in forward(m, x[:bs]).items()}
        with half():
            e = max(err(full[k], h) for k, h in forward(m, x[:bs]).items())
    img, s = x[:2 * rows, :IM], clock()
    first = written(m, img, rows=rows)                                                # beside the optimizer, as after an epoch
    t["sequences"] = 2 * rows / (clock() - s)
    peak["writing beside the optimizer"] = 0.0 if small_ else torch.cuda.max_memory_reserved() / 2 ** 30
    say(sequences_a_second=t["sequences"], half_against_full_precision=e)
    torch.save(m.state_dict(), tmp / "net.pt")
    np.savez(tmp / "ask.npz", images=img.cpu().numpy(), draws=0, seed=0, rows=rows)
    m = opt = None
    small_ or torch.cuda.empty_cache()
    go = lambda stop: subprocess.run([sys.executable, __file__, "write", "--folder", str(tmp), "--stop", str(stop), "--expect-gpu", a.expect_gpu], capture_output=True, text=True)
    a_, s = go(rows), clock()
    found = sorted(p.name for p in (tmp / "parts").glob("[0-9]*.npy"))
    b_ = go(-1)
    t["start"] = 60 + clock() - s                                                     # a start and this writing's second half; a minute more for a run's data and hashes
    stopped = {"codes": [a_.returncode, b_.returncode], "found after the stop": found, "codes that differ": int((np.load(tmp / "codes.npy") != first.cpu().numpy()).sum()) if b_.returncode == 0 else b_.stderr[-1500:]}
    say(after_a_planted_stop=stopped)
    m, tried = trained(swap("seq")).to(dev).eval(), {}
    first = None
    for name, patches, draws in (("the best one", rows, 0), ("9 a patch", 2 * max(1, rows // (1 + DRAWS)), DRAWS)):
        s = clock()
        c = written(m, img[:patches], draws, 1, rows)
        tried[name] = {"sequences a second": patches * (1 + draws) / (clock() - s)} | beside_pass(m, img[:patches], c[:, 0])
        if not draws:
            control = beside_pass(m, img[:patches], c[:, 0].roll(1, 0))
        say(**{name: tried[name]})
    k = min(12, patches)
    drawn = {"drawn sequences": surprise(m, img[:k].repeat_interleave(DRAWS, 0), c[:k, 1:].flatten(0, 1)), "control, the most probable ones": surprise(m, img[:patches], c[:, 0])}
    t["sequences"] = min(t["sequences"], *(q["sequences a second"] for q in tried.values()))
    peak["writing"] = 0.0 if small_ else torch.cuda.max_memory_reserved() / 2 ** 30
    say(control_the_next_patchs_codes=control, nats_a_cell_less_probable_than_draws=drawn)
    m, draw, codes = None, Maps(dev, 2 if small_ else 0), C(v[:few], 3)
    draw(codes[:min(32, few)], 3)
    s = clock()
    maps = draw(codes, 3)
    t["maps"], s = few / (clock() - s), clock()
    again = draw.codes(maps, 3)
    t["coded"], s = few / (clock() - s), clock()
    Q.pack(tmp / "maps.npz", maps.cpu().numpy())
    t["packed"] = few / (clock() - s)
    shutil.rmtree(tmp)
    val = views_of(D, "val", small_)                                                  # the true maps of every selection patch, coded and read back: this card must give the scores that are stored
    y, read = torch.from_numpy(np.stack([D.label(q) for q in val])).to(dev), {}
    for k in LV:
        g = draw(C(val, k), k)
        read[f"L{k}"] = {"mIoU": TF.score(PLAIN["confusion"](g, y, par, k)), "stored": STORED[k], "the next patch's labels": TF.score(PLAIN["confusion"](g, y.roll(1, 0), par, k)), "pixels right, %": 100 * float((g == par[k][y.long()])[y > 0].float().mean())}
    say(true_maps_read_back=read)
    spent = (time.time() - t0) / 3600 + 0.2                                           # 0.2: the short runs of every arm that come with this check
    r = {"when": TF.now(), "gpu": gpu, "speeds": t, "peak_GB": peak, "loss": {k: [q[0], q[-1]] for k, q in loss.items()}, "steps_skipped": skipped, "half_against_full_precision": e, "a_planted_stop": stopped,
         "every shape against one complete pass": tried, "control, the next patch's codes": control, "nats a cell less probable than draws": drawn, "codes that a map's round trip changes, %": 100 * float((again.cpu().numpy() != codes).mean()), "true maps read back": read,
         "limits": {"another code, % at most": Q.OTHER, "NEAR, nats": Q.NEAR, "further behind, % at most": Q.FAR, "draws, standard errors at most": Q.DRAWN, "hours": LIMIT, "GB": 72}, "precision": torch.get_float32_matmul_precision(),
         "plan": cuts(t, spent), "code_sha256": CODE}
    r["failed"] = [q for q, ok in {"numbers": all(map(math.isfinite, itertools.chain(*(q[5:] for q in loss.values())))), "half precision": e < 0.05, "memory": max(peak.values()) < 72, "precision": r["precision"] == "highest" and not torch.backends.cuda.matmul.allow_tf32,
                                   "the planted stop": stopped["codes"] == [9, 0] and found == ["0.npy"] and stopped["codes that differ"] == 0, **{f"one pass, {q}": Q.holds(z) for q, z in tried.items()}, "control, the next patch's codes": not Q.holds(control),
                                   "draws": abs(drawn["drawn sequences"]["standard errors"]) <= Q.DRAWN, "control, draws": abs(drawn["control, the most probable ones"]["standard errors"]) > Q.DRAWN, "true maps read back": all(q["pixels right, %"] > 98 if small_ else abs(q["mIoU"] - q["stored"]) < 0.05 for q in read.values()), "control, the next patch's labels": all(q["the next patch's labels"] < 50 for q in read.values()),
                                   "hours": r["plan"]["fits"]}.items() if not ok]
    r["ok"] = not r["failed"]
    TF.put(OUT / "cost.json", r)
    if r["ok"]:
        TF.put(OUT / "PLAN.json", r["plan"])
    print(json.dumps(r, indent=1))
    return 0 if r["ok"] else 1


# --------------------------------------------------------------------------------------------------------- the checks
def cmd_ref(a) -> int:
    """`.venv`: what our repo's own dataset writes for four training patches coarse to fine, and transformers' own model on it."""
    import torch
    from eo.data import map_vocab as MV
    from eo.data import reben_dataset as RD
    from transformers import LlamaForCausalLM
    lay = MV.for_total(85680)
    ds = RD.RebenDataset(RD.RebenSpec(split="train", fmt="123", base_vocab=lay.base_vocab, map_layout=lay.name), seed=42, batch=32)
    t = ds.views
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


def r1_r2() -> tuple:
    import torch
    z, TF = np.load(OUT / "ref.npz"), swap("seq")
    D, m, row, n = TF.Data("tokens"), network("seq", TF, 42).eval(), torch.tensor(base_ids()), PLACES
    x = torch.from_numpy(np.stack([D.image(v) for v in z["views"]]))
    ids, named, ends = tokens(x), np.full((len(x), n), -100), np.zeros(n, bool)
    for k in LV:
        named[:, np.arange(n)[READ[k]] + 1] = row[IMAGES + x[:, IM + k - 1].reshape(len(x), G)].numpy()
    ends[[BLOCK * (IM + k) - 1 for k in LV]] = True                                   # a map's end token: a target of our own way, not of this arm
    same = {"rows": np.array_equal(row[ids].numpy(), z["ids"]), "places": np.array_equal(z["positions"], np.broadcast_to(np.arange(n), (len(x), n))) and bool((z["attention"] == 1).all()),
            "targets": np.array_equal(named[:, ~ends], z["labels"][:, ~ends]), "an end token closes each map": set(z["labels"][:, ends].ravel().tolist()) == {int(row[EO])}, "four turns": len(set(D.at[int(v)][2] for v in z["views"])) == 4}
    r1 = {"ok": all(same.values()), "ctrl": not np.array_equal(row[tokens(x[:, [0, 1, 4, 3, 2]])].numpy(), z["ids"]), "failed": [k for k, v in same.items() if not v]}
    places = np.concatenate([np.arange(n)[READ[k]] for k in LV])
    states = lambda q: torch.stack([m.encoder.states(tokens(q))[i] for i in S.TAKE]).numpy()
    err = lambda p: float(max(np.linalg.norm(a[:, places] - b[:, places]) / np.linalg.norm(b[:, places]) for a, b in zip(p, z["states"])))
    with torch.no_grad():
        got, read = states(x), forward(m, x)
        e, codes, swapped = err(got), err(states(torch.cat([x[:, :IM], x[:, IM:].roll(1, 0)], 1))), err(states(x[:, [1, 0, 2, 3, 4]]))
    kept, new = all(np.array_equal(read[k].numpy(), got[-1][:, READ[k]]) for k in LV), m.state_dict()
    code, lin = network("code", swap("code"), 42).state_dict(), swap("lin").build("tokens", "linear", LV, 42).state_dict()
    body = SR.network()(True).state_dict()                                            # Section 19's own, before any decoder
    import terramind_ft_linear_reben as LR
    old = LR.swap("ours").build("tokens", "linear", LV, 42).state_dict()
    first = {"code": all(torch.equal(code[f"encoder.{k}"], q) for k, q in body.items()), "lin": set(lin) == set(old) and all(torch.equal(lin[k], q) for k, q in old.items()) and all(torch.equal(lin[f"encoder.{k}"], q) for k, q in body.items()),
             "seq": set(new) == set(code) and all(torch.equal(new[k][:len(q)] if "embed" in k else new[k], q) for k, q in code.items()), "every weight trains": all(p.requires_grad for p in m.parameters())}
    return r1, {"ok": bool(np.isfinite(got).all()) and e < 1e-4 and kept and all(first.values()), "ctrl": min(codes, swapped) > 100 * max(e, 1e-6), "error": e, "another patch's codes": codes, "the images exchanged": swapped,
                "the states that are read": kept, "first weights": first}


def small(n: int = 2, holes: bool = False):
    """A few training patches, their labels, and the sequence's network at its first weights in full precision. `holes`: patches with unlabelled pixels, which 39 of the 20,000 have."""
    import torch
    TF = swap("seq")
    D = TF.Data("tokens")
    t = D.v[D.v.split == "train"]
    v = np.array([t[(t.pos == p) & (t.k == k)].view.iloc[0] for p, k in ((1975, 0), (4593, 5))]) if holes else t.view.to_numpy()[::997][:n]
    x, y = (torch.from_numpy(np.stack([f(q) for q in v])) for f in (D.image, D.label))
    return TF, network("seq", TF, 42).eval(), v, x, y


def r3() -> dict:
    import torch
    TF, m, v, x, y = small(holes=True)
    with torch.no_grad():
        h = m.encoder.states(tokens(x))[-1].numpy()
        o = Q.scores(m, forward(m, x))
    w, to = labelled(y), {k: x[:, IM + k - 1].reshape(len(x), G) for k in LV}
    got = {k: float(q) for k, q in K.code_loss(o, to, w).items()}
    large = np.array([[[y[c, i * 120 // 224, j * 120 // 224] > 0 for j in range(224)] for i in range(224)] for c in range(len(x))])      # a pixel of the enlarged label is the one it came from

    def by_hand(k, weight=lambda n: n):
        W, b, s = m.levels[f"L{k}"].head.head[-1].weight.detach().numpy()[:, :, 0, 0].astype(np.float64), m.levels[f"L{k}"].head.head[-1].bias.detach().numpy().astype(np.float64), 0.0
        for c in range(len(x)):
            for i in range(G):
                r, q = divmod(i, 14)
                n = int(large[c, 16 * r:16 * r + 16, 16 * q:16 * q + 16].sum())
                z = W @ h[c, BLOCK * (IM + k - 1) + i].astype(np.float64) + b         # the token before the code
                s += weight(n) * (np.logaddexp.reduce(z) - z[int(x[c, IM + k - 1, r, q])])
        return s
    near = lambda a, b: abs(a - b) < 1e-4 * abs(b)
    partly = int(((w > 0) & (w < 256)).sum())
    stored_ = all(np.array_equal(stored(TF.PX.TOK)(v, k), to[k].numpy()) for k in LV)
    return {"ok": all(near(got[k], by_hand(k)) for k in LV) and partly > 0 and stored_, "ctrl": not any(near(got[k] / float(w.sum()), by_hand(k, lambda n: float(n > 0)) / float((w > 0).sum())) for k in LV),
            "cells without a label": int((w == 0).sum()), "partly labelled": partly, "loss": got}


def r4() -> dict:
    import torch
    _, m, _, x, _ = small(1)
    z, p = x.clone(), x.clone()
    z[0, IM + 1, 3, 8] = (z[0, IM + 1, 3, 8] + 1) % N                                 # L2, cell 50
    p[0, 1, 13, 13] = (p[0, 1, 13, 13] + 1) % 15360                                   # S1's last token
    with torch.no_grad():
        a, b, c = (Q.scores(m, forward(m, q)) for q in (x, z, p))
    d = lambda q: {k: (a[k] - q[k]).abs().amax(1)[0] / a[k].std() for k in LV}
    b, c = d(b), d(c)
    before, after, image = max(float(b[1].max()), float(b[2][:51].max())), min(float(b[2][51:].min()), float(b[3].min())), min(float(c[k].min()) for k in LV)
    return {"ok": before < 1e-6 and image > 1e-5, "ctrl": after > 1e-5, "largest change up to the code itself": before, "smallest change after it": after, "smallest change with S1's last token": image}


def r5() -> dict:
    import torch
    _, m, _, x, _ = small(2)
    seen = []
    c = write(m, x[:, :IM], 1, 7, look=lambda k, i, q: seen.append(q.clone()))
    with torch.no_grad():
        s = Q.scores(m, forward(m, torch.cat([x[:, None, :IM].expand(2, 2, IM, 14, 14), c.view(2, 2, 3, 14, 14)], 2).reshape(4, PLACES // BLOCK, 14, 14)))
    steps_, one = torch.stack(seen, 2).view(4, N, 3, G), torch.stack([s[k] for k in LV], 2)
    err = lambda p, q: float((p - q).norm() / (q - q.mean(1, keepdim=True)).norm())
    e, other = err(steps_, one), err(steps_.roll(2, 0), one)
    greedy = torch.equal(steps_[[0, 2]].argmax(1), c[:, 0])
    return {"ok": e < 1e-3 and greedy, "ctrl": other > 100 * max(e, 1e-6), "error": e, "another patch's states": other, "the first sequence holds the most probable codes": greedy}


def r6() -> dict:
    import torch
    _, m, _, x, _ = small(3)
    img, layers, depth = x[:, :IM], m.encoder.layers, S.DEPTH
    m.encoder.layers, S.DEPTH = layers[:3], 3                                         # three layers do: which numbers a code is drawn with is not the encoder's doing

    class Stop(Exception):
        pass
    try:
        plain, other = (written(m, img, 2, s, 3) for s in (42, 43))                   # three batches of a patch: a best and two drawn sequences each
        with tempfile.TemporaryDirectory() as t:
            seen, d = [], Path(t)

            def sign(i):
                seen.append(i)
                if seen.count(1) == 2:
                    raise Stop
            try:
                written(m, img, 2, 42, 3, d, sign)
                cut = False
            except Stop:
                cut = sorted(p.name for p in d.glob("*.npy")) == ["0.npy"]
            went = written(m, img, 2, 42, 3, d)
            (d / "2.npy").unlink()
            kept = [(d / f"{i}.npy").stat().st_mtime_ns for i in (0, 1)]
            after = written(m, img, 2, 42, 3, d)                                      # the same writing again: it finds what is there
            found = kept == [(d / f"{i}.npy").stat().st_mtime_ns for i in (0, 1)]
        first = write(m, img[1:2], 2, Q.batch_seed(42, 0))                            # the second batch under the first one's random numbers
        filled, last = written(m, img, 2, 42, 6), write(m, img[[2, 0]], 2, Q.batch_seed(42, 2))      # two batches of two patches: the last one is filled up with the first patch
        for k in LV:                                                                  # planted probabilities
            c = m.levels[f"L{k}"].head.head[-1]
            c.weight.data.zero_()
            c.bias.data.fill_(-30.0)
            c.bias.data[torch.tensor([7, 100, 4000])] = torch.tensor([0.5, 0.3, 0.2]).log()
        a, b, c = (written(m, img[:1], DRAWS, s) for s in (42, 42, 43))
    finally:
        S.DEPTH = depth
    d = a[:, 1:]
    share, lv = [float((d == q).float().mean()) for q in (7, 100, 4000)], [float((d[:, :, j] == 7).float().mean()) for j in range(3)]
    ok = {"shape": tuple(a.shape) == (1, 9, 3, G), "shares": max(abs(s - q) for s, q in zip(share, (0.5, 0.3, 0.2))) < 0.03, "every level draws": max(abs(q - 0.5) for q in lv) < 0.05, "the first is the best": bool((a[:, 0] == 7).all()),
          "a seed repeats": torch.equal(a, b), "sequences differ": all(not torch.equal(d[0, i], d[0, j]) for i in range(8) for j in range(i)), "a stop leaves the finished batch": cut, "a stopped writing gives the same codes": torch.equal(plain, went),
          "a finished batch is found again": found and torch.equal(plain, after), "the last batch is filled up": len(filled) == 3 and torch.equal(filled[2], last[0])}
    ctrl = {"another seed": not torch.equal(a, c), "a stopped writing against another seed's": not torch.equal(went, other) and torch.equal(went[:, 0], other[:, 0]),
            "a batch under another batch's random numbers": not torch.equal(went[1:2], first) and torch.equal(went[1:2, 0], first[:, 0]), "what fills a batch is not returned": not torch.equal(filled[2], last[1])}
    return {"ok": all(ok.values()), "ctrl": all(ctrl.values()), "failed": [k for k, v in (ok | ctrl).items() if not v], "shares": share}


def r7() -> dict:
    import torch
    import reben_paths as RP
    TF = swap("seq")
    draw, own = Maps("cpu", 4), RP.OUT
    out, ctrl = {}, {}
    z, t = np.load(own / "gen" / "s42" / "chain" / "chunk_0003.npz"), RP.test_views()
    t = np.asarray(t.view if hasattr(t, "view") and hasattr(t, "columns") else t).astype(np.int64)
    at = [int(np.flatnonzero(t == v)[0]) for v in z["views"][:4]]
    same = lambda p, q: float((np.asarray(p) == np.asarray(q)).mean())
    for k in LV:
        m = np.load(own / "maps" / "s42" / f"chain_L{k}.npy", mmap_mode="r")[at][:, :2].reshape(8, NATIVE, NATIVE)
        g = draw(z[f"L{k}"][:4, :2].reshape(8, G).astype(np.int64), k)
        keep, draw.assign[k] = draw.assign[k], draw.assign[k][:1] + draw.assign[k][2:] + draw.assign[k][1:2]      # every class wears the next one's colour
        other = draw(z[f"L{k}"][:1, :2].reshape(2, G).astype(np.int64), k)
        draw.assign[k] = keep
        out[f"our own way's maps, L{k}"], ctrl[f"another palette, L{k}"], ctrl[f"the next patch, L{k}"] = same(g, m), same(other, m[:2]), same(g.numpy(), np.roll(m, 2, 0))
    D, C = TF.Data("tokens"), stored(TF.PX.TOK)
    v = np.sort(D.v.view[D.v.split == "val"].to_numpy())[::333][:12]
    y, up = np.stack([D.label(q) for q in v]), TF.parents()
    for k in LV:
        g, truth = draw(C(v, k), k).numpy(), up[k][y]
        out[f"the stored true codes, L{k}"], ctrl[f"the next patch's codes, L{k}"] = same(g, truth), same(g, np.roll(truth, 1, 0))
        out[f"labels coded once more, L{k}"], ctrl[f"the next patch's codes again, L{k}"] = same(draw.codes(truth.astype(np.uint8), k), C(v, k)), same(draw.codes(truth.astype(np.uint8), k), C(np.roll(v, 1), k))
    vote = draw.vote(torch.from_numpy(z["L1"][:1].astype(np.int64)), 1)
    maps = np.stack([np.asarray(draw(z["L1"][:1, j].astype(np.int64), 1))[0] for j in range(DRAWS)])
    hand = np.array([[np.bincount(maps[:, i, j], minlength=NCLS[1] + 1).argmax() for j in range(NATIVE)] for i in range(NATIVE)])      # argmax takes the lower class on a tie
    return {"ok": min(out.values()) > 0.985 and min(q for n, q in out.items() if "own way" in n) > 0.999 and np.array_equal(vote[0], hand), "ctrl": max(ctrl.values()) < 0.95, "same": out, "control": ctrl}


def r8() -> dict:
    global OUT
    keep, got = OUT, {}
    full, lone = {"rates": list(RATES), "lin": True}, {"rates": [RATES[0]], "lin": False}
    lo, hi = RATES
    pair = {(a, r, 42): 40.0 for a in PAIR for r in RATES}
    done = pair | {(a, lo, 43): 40.0 for a in PAIR}
    lin = {("lin", lo, s): 50.0 for s in SEEDS}
    R = lambda t, p=full: (lambda r: r.get("run") or r.get("stop") or (r["rate"], r["alone"]["code"], r["alone"]["seq"], "lin" in r))(rule(t, p))
    want = {"nothing": (R({}), ("code", lo, 42)), "one": (R({("code", lo, 42): 40.0}), ("seq", lo, 42)), "the first rate": (R({k: v for k, v in pair.items() if k[1] == lo}), ("code", hi, 42)),
            "one rate left": (R({k: v for k, v in pair.items() if k[1] == lo}, lone), ("code", lo, 43)), "level": (R(pair), ("code", lo, 43)),
            "the second is better": (R(pair | {("code", hi, 42): 41.1}), ("code", hi, 43)), "just level": (R(pair | {("code", hi, 42): 40.9}), ("code", lo, 43)),
            "half a point over the mean": (R(pair | {("code", hi, 42): 41.0}), ("code", hi, 43)), "the first is better": (R(pair | {("seq", lo, 42): 47.0}), ("code", lo, 43)),
            "a rate one arm loses": (R(pair | {("seq", hi, 42): None, ("code", hi, 42): 60.0}), ("code", lo, 43)), "the first rate lost": (R(pair | {("seq", lo, 42): None}), ("code", hi, 43)),
            "no rate": (R(pair | {("seq", lo, 42): None, ("code", hi, 42): None}), "no rate is left at which both arms held together"), "one seed short": (R({k: v for k, v in done.items() if k != ("seq", lo, 43)}), ("seq", lo, 43)),
            "a second seed apart": (R(done | {("seq", lo, 43): None}), f"{NAME.format('seq', lo, 43)} came apart"), "the pair done": (R(done), ("lin", lo, 42)), "one linear run": (R(done | {("lin", lo, 42): 50.0}), ("lin", lo, 43)),
            "all": (R(done | lin), (lo, lo, lo, True)), "all, no linear layers": (R(done, lone), (lo, lo, lo, False)), "arms that would differ": (R(done | lin | {("code", hi, 42): 41.0, ("seq", hi, 42): 38.0}), (lo, hi, lo, True))}
    bad = [k for k, (g, w) in want.items() if g != w]
    # the order of the steps in a folder that gets filled, the opening of the test patches, and the hours
    t = {"step": {"code": 0.28, "seq": 0.55, "lin": 0.32}, "pass": {"code": 12.0, "seq": 30.0, "lin": 15.0}, "save": 4.0, "start": 100.0, "sequences": 100.0, "maps": 600.0, "coded": 800.0, "packed": 5000.0}
    p = cuts(t, 0.5)
    seq = (14 * (625 * 0.55 + 30 + 40 + 20 + 4) + 2 * (2 * 70 + 3 * 20) + 100) / 60
    code, line = (14 * (625 * 0.28 + 12 + 20 + 4) + 2 * (2 * 12 + 3 * 20) + 100) / 60, (14 * (625 * 0.32 + 15 + 4) + 2 * 2 * 15 + 100) / 60
    test = {"code": (100 + 24 + 200 + 24) / 60, "seq": (100 + 400 + 200 + 24) / 60, "lin": (100 + 2 * (30 + 20 + 15 + 8)) / 60}
    hand = 0.5 + (3 * (seq + code) + 4 * (test["code"] + test["seq"]) + 2 * line + 4 * test["lin"]) / 60
    slow = lambda f: cuts(t | {"step": {k: q * f for k, q in t["step"].items()}}, 0.5)
    order = [(q := slow(f))["cut"] + ("" if q["fits"] else ", and still too long") for f in (1.0, 1.15, 1.8, 4.0)]
    went, shut, tight = [], [], []

    def put(f: str, **kw) -> None:
        (OUT / f).parent.mkdir(parents=True, exist_ok=True)
        (OUT / f).write_text(json.dumps(kw))

    def refuses(f) -> bool:
        try:
            f()
            return False
        except SystemExit:
            return True
    try:
        with tempfile.TemporaryDirectory() as d:
            OUT = Path(d)
            put("gate.json", ok=True, code_sha256=CODE)
            went.append(steps(11.0)[0])
            put("PLAN.json", **p | {"code_sha256": "another version"})
            shut.append(refuses(lambda: steps(11.0)))
            put("PLAN.json", **p)
            left, m = 12 - 0.5, p["minutes"]                                          # the hours that are left once the check has taken half an hour, step by step
            for more in (-0.02, 0.02):                                                # just too short for the pair and its test maps, and just enough
                tight.append(steps(p["hours"] - 0.5 - (2 * line + 4 * test["lin"]) / 60 + more)[0].split()[0])
            for _ in range(60):
                s = steps(left)
                if not s or s[0].split()[0] in ("STOP", "NO"):
                    went.append(s[0] if s else "ALL")
                    break
                w = s[0].split()
                went.append(s[0])
                left -= m[f"train {w[2]}"] / 60 if w[0] == "train" else m[f"predict {w[2].split('_')[1]}"] / 60 if w[0] == "predict" else 0
                if w[0] == "train":
                    n = NAME.format(w[2], float(w[4]), int(w[6]))
                    if w[2] == "seq" and w[6] == "43":                                # stopped after 9 epochs, whose files are there: it goes on although a whole run would not fit
                        whole = pair_needs(p, state())
                        for i in range(9):
                            put(f"runs/{n}/epochs/{i:03d}.npz")
                        part = pair_needs(p, state())
                        tight += [abs(whole - part - m["train seq"] * 8 / 14) < 1e-9, steps((whole + part) / 120)[0] == s[0], steps(part / 60 - 0.01)[0].split()[0]]
                    shut.append(refuses(lambda: allowed(n)) and refuses(lambda: cmd_open(argparse.Namespace(part="lin"))))      # nothing opens while a run is missing
                    put(f"runs/{n}/done.json", run=n, diverged=None, reread_ok=True, wrong_image_ok=True, top_ok=True, top=3, miou={"3": {"L1": 60.0, "L2": 40.0, "L3": 20.0}})
                if w[0] == "open":
                    (OUT / GO[w[2]]).write_text(json.dumps({"runs": state()[w[2]], "code_sha256": CODE}))
                if w[0] == "predict":
                    shut.append(allowed(w[2]) in GO)
                    for q in ("test", "val"):
                        put(f"runs/{w[2]}/maps_{q}_{w[4]}/metadata.json")
            few = steps(11.0)
            (OUT / "runs" / NAME.format("lin", lo, 43) / "done.json").unlink()
            late = [steps(h)[0].split()[0] for h in (0.1, 5.0)]
            (OUT / GO["pair"]).write_text(json.dumps({"runs": state()["pair"], "code_sha256": "another version"}))
            shut.append(refuses(lambda: allowed(NAME.format("seq", lo, 42))))
            put(f"runs/{NAME.format('seq', lo, 43)}/done.json", run="x", diverged=None, reread_ok=True, wrong_image_ok=False, top_ok=True, top=3, miou={"3": {"L1": 1.0}})
            shut.append(refuses(state))
    finally:
        OUT = keep
    T_ = lambda a, r, s: f"train --arm {a} --lr {r:g} --seed {s}"
    P_ = lambda a: [f"predict --run {NAME.format(b, lo, s)} --save {v}" for v in SAVES for b in a for s in SEEDS]
    path = ["cost", *(T_(a, r, 42) for r in RATES for a in PAIR), T_("code", lo, 43), T_("seq", lo, 43), "open --part pair", *P_(PAIR), T_("lin", lo, 42), T_("lin", lo, 43), "open --part lin", *P_(("lin",)), "ALL"]
    ok = {"the rule": not bad, "hours by hand": abs(p["hours"] - hand) < 1e-9, "cuts in order": order == ["nothing", "the linear layers", "the linear layers and the second rate", "the linear layers and the second rate, and still too long"],
          "the steps": went == path, "what must stay shut does": all(shut), "nothing left": few == [], "the linear layers only if they fit": late == ["NO", "train"], "the pair only if it fits": tight == ["NO", "train", True, True, "NO"], "the hours last": left >= -1e-9}
    return {"ok": all(ok.values()), "ctrl": R(pair | {("code", hi, 42): 41.0}) != R(pair | {("code", hi, 42): 40.9}) and rule(pair | {("code", hi, 42): 41.0}, full, 0.6)["run"] == ("code", lo, 43), "failed": [k for k, v in ok.items() if not v] + bad,
            "hours": p["hours"], "minutes": p["minutes"], "order": order}


def tiny(tag: str, arm: str, *args, resume: bool = False, look: bool = False) -> dict:
    """Two epochs of two steps on the CPU, three layers deep, in this gate's own scratch folder; `look` also writes the selection maps of both saves (R12)."""
    d = OUT / "gate_smoke" / tag
    if d.exists():
        shutil.rmtree(d)
    env = {k: v for k, v in os.environ.items() if k not in ("TMFT_OUT", "TMFT_SAME_OUT", "TMFT_SAME_REBEN_OUT")} | {"TMFT_SEQ_REBEN_OUT": str(d), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2"), "CUDA_VISIBLE_DEVICES": "", "TMFT_LAYERS": "3"}
    run = lambda *x: subprocess.run([sys.executable, __file__, *x], env=env, capture_output=True, text=True)
    go = lambda *x: run("train", "--arm", arm, "--lr", "1e-4", *args, "--smoke", "cpu", "--expect-gpu", "none", *x)
    if resume and (z := go("--die-after", "1")).returncode != 9:
        raise SystemExit(f"{tag}: {z.stderr[-3000:]}")
    z = go()
    if z.returncode or (resume and "resumed after epoch 1" not in z.stdout):
        raise SystemExit(f"{tag}: rc {z.returncode}\n{z.stdout[-1000:]}\n{z.stderr[-3000:]}")
    p = next((d / "runs").glob("*/done.json"))
    r = json.loads(p.read_text())
    r["epochs"] = {} if arm == "lin" else kept_epochs(d, r["run"])
    if look:
        for sv in SAVES:
            if (z := run("predict", "--run", r["run"], "--save", sv, "--smoke", "cpu", "--expect-gpu", "none")).returncode:
                raise SystemExit(f"{tag}, {sv}: {z.stderr[-3000:]}")
        r["maps"] = looked(p.parent, r, arm)
    shutil.rmtree(d)
    return r


def kept_epochs(folder: Path, run: str) -> dict:
    global OUT
    keep, OUT = OUT, folder
    try:
        return {e: q.tolist() for e, q in epochs(run).items()}
    finally:
        OUT = keep


def looked(rd: Path, r: dict, arm: str) -> dict:
    """R12: the scores of the written selection maps against the run's own; drawn maps against their codes; what an epoch left behind against the maps."""
    import torch
    TF = swap(arm)
    D = TF.Data("tokens")
    v = views_of(D, "val", True)
    y, up, out = torch.from_numpy(np.stack([D.label(x) for x in v])), {k: torch.from_numpy(q.astype(np.int64)) for k, q in TF.parents().items()}, {"n": len(v)}
    draw, whole = Maps("cpu", 2), lambda f: torch.from_numpy(np.stack([f[i] for i in range(len(f))]))
    for sv, name in FILE.items():
        d = rd / f"maps_val_{sv}"
        maps = {w: {k: whole(Q.Packed(d / f"{w}_L{k}.npz")) for k in LV} for w in ("best", "wrong")}
        z = {w: {f"L{k}": TF.score(PLAIN["confusion"](q[k], y, up, k)) for k in LV} for w, q in maps.items()}
        own, other = {"best": ("selection_miou", "wrong_image_miou"), "top": ("top_miou", "top_wrong_image_miou")}[name] if arm == "lin" else (f"{name}_reread", f"{name}_wrong_image_miou")      # the names of each loop's record
        out[sv] = {"best": z["best"] == (r[own] if arm == "lin" else r[own]["best"]), "wrong": z["wrong"] == r[other], "another patch's differs": z["wrong"] != z["best"], "scores": z}
        if arm == "lin":
            out[sv]["drawn"] = all(np.array_equal(whole(Q.Packed(d / f"round_L{k}.npz"))[:2], draw(draw.codes(maps["best"][k][:2], k), k)) for k in LV) and len(Q.Packed(d / "path_L3.npz")) == len(v)
        else:
            c, p = np.load(d / "codes.npz")["drawn"], {k: Q.Packed(d / f"drawn_L{k}.npz") for k in LV}
            out[sv]["drawn"] = all(len(p[k]) == len(v) and p[k][1].shape == (DRAWS, NATIVE, NATIVE) and np.array_equal(p[k][1][:2], draw(c[1, :2, k - 1].astype(np.int64), k).numpy()) for k in LV)
            t, (a, b, q) = y.numpy(), (maps["best"][k].numpy() for k in LV)
            P1, P2 = (TF.parents()[k] for k in (1, 2))                                # `counted` once more, by hand
            on, w3, bad = t > 0, (t > 0) & (q != t), (a != P1[q]) | (b != P2[q])
            some = w3 | on & ((a != P1[t]) | (b != P2[t]))
            e = r["top"] if sv == "score" else r["best"]["epoch"]
            out[sv]["counts"] = r["epochs"][e] == [int(s.sum()) for s in (on, some, some & bad, w3, w3 & bad)]
    return out


def r11_r12() -> tuple:
    from concurrent.futures import ThreadPoolExecutor
    s42 = ("--seed", "42")
    jobs = {f"{a}_{w}": (a, s42 if w != "other" else ("--seed", "43"), {"look": w == "whole", "resume": w == "resumed"}) for a in ("seq", "code", "lin") for w in (("whole", "resumed", "other") if a == "seq" else ("whole", "resumed"))}
    with ThreadPoolExecutor(int(os.environ.get("JOBS", 1))) as ex:
        x = {k: v.result() for k, v in {k: ex.submit(tiny, k, a, *g, **kw) for k, (a, g, kw) in jobs.items()}.items()}
    h = {k: v["last_weights_sha256"] for k, v in x.items()}
    before = {s: json.loads((BASE / "same_reben" / "runs" / f"ours_pretrained_lr2e-05_s{s}" / "done.json").read_text())["views"] for s in SEEDS}      # Section 19's patches, epoch by epoch
    seen = {k: all(before[43 if "other" in k else 42][e] == q for e, q in v["views"].items()) and len(v["views"]) == 2 for k, v in x.items()}
    fine = {k: not v["diverged"] and v["encoder_moved"] and "vote" not in v and math.isfinite(v["best"]["ce"]) and (k.startswith("lin") or sorted(v["epochs"]) == [1, 2]) for k, v in x.items()}
    same = {a: h[f"{a}_whole"] == h[f"{a}_resumed"] and x[f"{a}_whole"]["miou"] == x[f"{a}_resumed"]["miou"] and x[f"{a}_whole"]["epochs"] == x[f"{a}_resumed"]["epochs"] for a in ("seq", "code", "lin")}
    look = {a: x[f"{a}_whole"]["maps"] for a in ("seq", "code", "lin")}
    good = {a: all(q[s][w] for s in SAVES for w in ("best", "wrong", "drawn", *(("counts",) if a != "lin" else ()))) for a, q in look.items()}
    return ({"ok": all(same.values()) and all(fine.values()) and all(seen.values()), "ctrl": h["seq_other"] != h["seq_whole"] and x["seq_other"]["views"] != x["seq_whole"]["views"], "same": same, "failed": [k for q in (seen, fine) for k, v in q.items() if not v],
             "main_memory_GB": max(v["main_memory_GB"] for v in x.values())},
            {"ok": all(good.values()), "ctrl": all(q[s]["another patch's differs"] for q in look.values() for s in SAVES), "good": good, "patches": look["seq"]["n"], "scores": {a: q["score"]["scores"] for a, q in look.items()}})


def r14() -> dict:
    """The card's check in small, on the processor. Only the hours may fail, and both of its controls must be caught."""
    d = OUT / "gate_smoke" / "cost"
    if d.exists():
        shutil.rmtree(d)
    env = {k: v for k, v in os.environ.items() if k not in ("TMFT_OUT", "TMFT_SAME_OUT", "TMFT_SAME_REBEN_OUT")} | {"TMFT_SEQ_REBEN_OUT": str(d), "CUDA_VISIBLE_DEVICES": "", "TMFT_LAYERS": "3"}
    z = subprocess.run([sys.executable, __file__, "cost", "--smoke", "cpu", "--expect-gpu", "none"], env=env, capture_output=True, text=True)
    f = d / "cost.json"
    if not f.exists():
        raise SystemExit(f"R14: rc {z.returncode}\n{z.stdout[-1500:]}\n{z.stderr[-3000:]}")
    r = json.loads(f.read_text())
    control, draws = r["control, the next patch's codes"], r["nats a cell less probable than draws"]
    out = {"ok": set(r["failed"]) <= {"hours"} and (d / "PLAN.json").exists() == (not r["failed"]), "ctrl": not Q.holds(control) and abs(draws["control, the most probable ones"]["standard errors"]) > Q.DRAWN, "failed": r["failed"],
           "the next patch's codes": control, "draws": draws, "the pass names another code, %": {k: q["the pass names another code, %"] for k, q in r["every shape against one complete pass"].items()}, "a planted stop": r["a_planted_stop"], "speeds": r["speeds"]}
    shutil.rmtree(d)
    return out


CHECKS = {"R1,R2": r1_r2, "R3": r3, "R4": r4, "R5": r5, "R6": r6, "R7": r7, "R8": r8, "R14": r14, "R11,R12": r11_r12}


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
    p = {n: sub.add_parser(n) for n in ("ref", "gate", "cost", "next", "train", "open", "predict", "write")}
    for n in ("cost", "train", "predict", "write"):
        p[n].add_argument("--expect-gpu", required=True)
    for n in ("cost", "train", "predict"):
        p[n].add_argument("--smoke", choices=("cpu", "gpu"))
    p["gate"].add_argument("--only", default="", help="R3+R4, ... (R1,R2 and R11,R12 go together)")
    p["next"].add_argument("--hours", type=float, required=True)
    p["train"].add_argument("--arm", choices=(*PAIR, "lin"), required=True)
    p["train"].add_argument("--lr", type=float, choices=RATES, required=True)
    p["train"].add_argument("--seed", type=int, choices=SEEDS, required=True)
    p["train"].add_argument("--die-after", type=int, default=0)
    p["open"].add_argument("--part", choices=GO, required=True)
    p["predict"].add_argument("--run", required=True)
    p["predict"].add_argument("--save", choices=SAVES, required=True)
    p["write"].add_argument("--folder", required=True)
    p["write"].add_argument("--stop", type=int, default=-1)
    a = ap.parse_args()
    return {"ref": cmd_ref, "gate": cmd_gate, "cost": cmd_cost, "next": cmd_next, "train": cmd_train, "open": cmd_open, "predict": cmd_predict, "write": cmd_write}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
