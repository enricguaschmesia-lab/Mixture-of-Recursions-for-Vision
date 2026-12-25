#!/usr/bin/env python
"""Paper C, C16.T: TerraMind-B as one model for the one model's four tasks, against TerraMind-B on each task alone. `mor` env.

The rules are in docs/plans/paper_c_c16_scaling.md, "C16.T". One released encoder, one decoder per task, all of it trained:
    BEN v2 (S2, 19 labels) | CloudSen12 (4 classes) | PASTIS, seven dates (19 classes, void neither trained on nor predicted) |
    KuroSiwo (three S1 dates, each with the DEM; 4 classes)
Commands:
    lists   --seed S                     the examples of every update, for the shared run and each single-task run, with hashes
    train   --tasks all|T --lr --seed    one run, resumable
    next                                 the runs that may start now, by the rule (decide)
    gate    [--only G1 ...]              G1-G10
    chosen                               the 15 runs that may touch test
    predict --run R --split val|test     per-sample results at both saves; test needs its own go (GO_TEST)
    read    [--split val]                the final read, by the page's rules (val: a rehearsal, against stand-ins)

DATES. Each date goes through the encoder on its own; PASTIS's seven are averaged. KuroSiwo's three are averaged or joined in date
order (--form), the better one on validation for TerraMind-B alone at seed 42, the average within 0.5 points.
UPDATES. 7,104, each with every task the run trains; a task's exposure is M1's, spread evenly and exact; the examples are M1's own
draws (terramind_four_plan.py). A single-task run is the shared run without the other three tasks: same updates, same examples.
LOSS. The mean of the tasks' losses: binary cross-entropy over the 19 labels, or the pixel mean of the cross-entropy on the native
grid (PASTIS 128 px). Schedule, M1's shape: warm-up over 354 updates, flat to 5,753, linear to 0 at 7,104. AdamW, decay 0.05, clip 1.
SAVES. Validation is read 15 times. Kept: the last weights, and those with the lowest validation loss (mean over the run's tasks).
SCORES. BEN macro F1 at 0.5 (eo/eval/ben.f1_macro_tm). Maps: eo/maps/scoring.Confusion over the split; CloudSen12's 3 x 3 crops by
eo/maps/tiling.stitch on class probabilities.
TEST. An audit hook refuses to open any test file or source archive in every command but `predict --split test`.

GATES, each with a control that must fail
G1  the network's inputs equal the source readers' own standardized inputs (control: the next sample's)
G2  those inputs, through TerraMind's tokenizers, give the tokens M1' was trained on for that very view, >= 98% on a CPU (control:
    the same sample one turn further)
G3  the encoder equals the released file for all three inputs (control: a fresh one), and a task's decoder starts the same alone and
    shared (control: another seed)
G4  mixing: with a task's weight at 0 its decoder's trained weights do not move, the others' and the encoder's do (control: that task's
    images sent through another decoder); the shared run with one task's weight alone equals that task's own run, weight for weight and
    with the same running averages in the batch norms, so no other task's image passed that decoder (control: another seed)
G5  scoring: the true maps read 100 through the same path, crops and stitching included, and random maps read what torchmetrics
    reads (control: the crops in another order); averaging 8 turns changes nothing for a network without a direction (control: not
    turned back)
G6  the choice rule on made-up tables (control: another margin changes the choice)
G7  a stopped and resumed run ends where an uninterrupted one does (control: another seed)
G8  a test file cannot be opened (control: a validation file can), and only the 15 chosen runs may be predicted on test
G10 the final read's words on made-up scores, one set for each outcome, and its refusal of a chosen run that does not read back its score
    or does not need its image (control: the difference with its sign turned, and a sound run)
G9  each single-task list is the shared run's list for that task, the exposures are exact, and the trainer reads what the list says
    (control: another seed's list)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "eo"), str(Path(__file__).resolve().parent)]

OUT = Path(os.environ.get("TMFT4_OUT", "/data/enric/reports/paper_c/thread1/tm_shared/tmft4"))
PLAN = Path(os.environ.get("TMFT4_PLAN", "/data/enric/reports/paper_c/thread1/tm_shared/tmft4/plan"))
PACK = Path(os.environ.get("TMFT4_PACK", "/data/enric/data/tmft4/pack"))
RUNS = OUT / "runs"
TASKS = ("ben", "cloudsen12", "pastis", "kurosiwo")
EXPOSURE = {"ben": 240000, "cloudsen12": 200000, "pastis": 28416, "kurosiwo": 108000}
N_OUT = {"ben": 19, "cloudsen12": 4, "pastis": 19, "kurosiwo": 4}
NATIVE = {"cloudsen12": 224, "pastis": 128, "kurosiwo": 224}
U, WARM, FLAT_TO, EVALS = 7104, 354, 5753, 15
WD, CLIP = 0.05, 1.0
GRID, MARGIN = (2e-5, 5e-5, 1e-4), 0.5
SEEDS = (42, 43, 44)
GB2 = {"ben": 75.61, "cloudsen12": 62.00}                  # GEO-Bench-2's TerraMind-B on test; the floor is 5 points under
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
CODE = sha(__file__)
now = lambda: time.strftime("%F %T %Z")
EVAL_AT = tuple(round(U * i / EVALS) for i in range(1, EVALS + 1))


def put(p: Path, r) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_suffix(f"{p.suffix}.tmp{os.getpid()}")                      # two pods may write the same record
    q.write_text(json.dumps(r, indent=1, default=float))
    os.replace(q, p)


# ------------------------------------------------------------------------------------------------ the test split is shut
class TestSplit(PermissionError):
    pass


OPEN = {"test": False}


def _guard(event, args):
    if event == "open" and not OPEN["test"] and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.fspath(args[0])
        p = p.decode() if isinstance(p, bytes) else p
        if p.endswith(".tortilla") or "geobench2_test" in p or "/pack_test" in p or p.rsplit("/", 1)[-1].startswith(tuple(f"{t}_test_" for t in TASKS)):
            raise TestSplit(f"refused: {p}")


sys.addaudithook(_guard)


# --------------------------------------------------------------------------------------------------- the data
class Array:
    """Positioned reads from an .npy file: no memory map, so main memory stays small and threads do not wait on each other."""

    def __init__(self, path):
        with open(path, "rb") as f:
            v = np.lib.format.read_magic(f)
            shape, fortran, self.dtype = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
            self.at = f.tell()
        assert not fortran
        self.n, self.shape, self.fd = shape[0], shape[1:], os.open(path, os.O_RDONLY)
        self.size = int(np.prod(self.shape)) * self.dtype.itemsize

    def read(self, i: int, lo: int = 0, hi: int | None = None) -> np.ndarray:
        """Row i, or its first axis from lo to hi."""
        i, hi = int(i), self.shape[0] if hi is None else hi
        if not (0 <= i < self.n and 0 <= lo < hi <= self.shape[0]):
            raise IndexError((i, lo, hi))
        x = np.empty((hi - lo, *self.shape[1:]), self.dtype)
        if os.preadv(self.fd, [memoryview(x).cast("B")], self.at + i * self.size + lo * (self.size // self.shape[0])) != x.nbytes:
            raise OSError(f"short read at row {i}")
        return x


class Data:
    """One split's images and labels, by a sample's row in its task's own table."""

    def __init__(self, split: str, tasks=TASKS):
        if split == "test" and not OPEN["test"]:
            raise TestSplit("the test split is read once, at the end")
        d = PACK if split != "test" else Path(f"{PACK}_test")
        self.x, self.y, self.rows = ({t: f(d / f"{t}_{split}_{k}.npy") for t in tasks} for k, f in (("x", Array), ("y", Array), ("rows", np.load)))
        self.at = {t: {int(r): i for i, r in enumerate(v)} for t, v in self.rows.items()}

    def item(self, t: str, row: int, k: int = 0, y0: int = 0, x0: int = 0):
        """(image, label) of one view: cut, then turned, both alike."""
        from eo.geobench.s2 import dihedral
        i = self.at[t][int(row)]
        if t == "ben":
            return dihedral(self.x[t].read(i), int(k)), self.y[t].read(i)
        if t == "cloudsen12":
            y0, x0 = int(y0), int(x0)
            im = np.moveaxis(self.x[t].read(i, y0, y0 + 224)[:, x0:x0 + 224], -1, 0)
            return dihedral(im, int(k)), dihedral(self.y[t].read(i, y0, y0 + 224)[:, x0:x0 + 224], int(k))
        return dihedral(self.x[t].read(i), int(k)), dihedral(self.y[t].read(i), int(k))

    def stream(self, batches, threads: int = 4, ahead: int = 4):
        """batches: an iterable of {task: [(row, k, y0, x0), ...]}. Yields {task: (images, labels)} in order, read ahead by threads."""
        import torch
        with ThreadPoolExecutor(threads) as ex:
            it, q = iter(batches), []
            while True:
                while len(q) < ahead:
                    b = next(it, None)
                    if b is None:
                        break
                    q.append({t: [ex.submit(self.item, t, *map(int, e)) for e in v] for t, v in b.items()})
                if not q:
                    return
                g = {t: [f.result() for f in v] for t, v in q.pop(0).items()}
                yield {t: tuple(torch.from_numpy(np.stack([a[j] for a in v])) for j in (0, 1)) for t, v in g.items()}


def standard(t: str, x):
    """Stored images -> the encoder's inputs, by the source modules' own rules: a dict of inputs, dates side by side in the batch."""
    import torch
    from eo.geobench import s2 as G
    from eo.terramesh_tok import contract as C
    if t == "ben":
        return {"S2L2A": G.standardize(G.resample(x.float()))}
    if t == "cloudsen12":
        return {"S2L2A": G.standardize(G.fill_nodata(x.float())[0])}
    if t == "pastis":
        return {"S2L2A": G.standardize(G.resample(G.assemble_pastis(x.flatten(0, 1).float(), G.CHOSEN_IMPUTATION)))}
    z = lambda m, a: torch.nan_to_num((a - torch.tensor(C.V1_TOK_MEAN[m], device=a.device, dtype=torch.float32).view(1, -1, 1, 1))
                                      / torch.tensor(C.V1_TOK_STD[m], device=a.device, dtype=torch.float32).view(1, -1, 1, 1), nan=0.0)
    return {"S1GRD": z("S1GRD", x[:, 1:].reshape(-1, 2, 224, 224)), "DEM": z("DEM", x[:, :1]).repeat_interleave(3, 0)}


# ------------------------------------------------------------------------------------------------- the examples
COLS = ("epoch", "row", "view", "k", "y0", "x0")


class Examples:
    """The plan's draws, cut into updates: update u holds a task's draws floor(u T / U) to floor((u + 1) T / U)."""

    def __init__(self, seed: int):
        p = PLAN / f"plan_s{seed}.npz"
        z = np.load(p)
        self.sha = sha(p)
        self.p = {t: np.column_stack([z[f"{t}_{c}"] for c in COLS]).astype(np.int64) for t in TASKS}
        assert {t: len(v) for t, v in self.p.items()} == EXPOSURE

    def at(self, t: str, u: int) -> np.ndarray:
        T = EXPOSURE[t]
        return self.p[t][u * T // U: (u + 1) * T // U]


def view(e) -> tuple:
    return tuple(int(e[COLS.index(c)]) for c in ("row", "k", "y0", "x0"))


def cmd_lists(a) -> int:
    """One file per run: (update, epoch, row, view, k, y0, x0) per task, by the function the trainer calls."""
    X = Examples(a.seed)
    rec = {"plan_sha256": X.sha, "code_sha256": CODE, "updates": U, "columns": ["update", *COLS]}
    for net in ("all", *TASKS):
        ts = TASKS if net == "all" else (net,)
        d = {t: np.concatenate([np.column_stack([np.full(len(X.at(t, u)), u), X.at(t, u)]) for u in range(U)]).astype(np.int32) for t in ts}
        f = OUT / "lists" / f"{net}_s{a.seed}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **d)
        rec[net] = {"file": f.name, "sha256": sha(f), "tasks": {t: {"examples": len(v), "sha256": hashlib.sha256(v.tobytes()).hexdigest(),
                    "fewest_an_update": int(np.bincount(v[:, 0], minlength=U).min()), "most_an_update": int(np.bincount(v[:, 0]).max())} for t, v in d.items()}}
    put(OUT / "lists" / f"lists_s{a.seed}.json", rec)
    print(json.dumps({n: {t: v["sha256"][:12] for t, v in rec[n]["tasks"].items()} for n in ("all", *TASKS)}))
    return 0


# ------------------------------------------------------------------------------------------------- the network
def build(tasks, seed: int, form: str = "mean", pretrained: bool = True):
    """One encoder and a decoder for each task. A decoder's first weights depend on the seed and its task alone."""
    import functools
    import torch
    from torch import nn
    from terramind_ft_cost import Level
    from terratorch.registry import BACKBONE_REGISTRY as B

    class Labels(nn.Module):
        def __init__(self, d: int, n: int):
            super().__init__()
            self.drop, self.out = nn.Dropout(0.1), nn.Linear(d, n)

        def forward(self, feats, size=None):
            return self.out(self.drop(feats[-1].mean(1)))

    class Four(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(seed)
            self.encoder = B.build("terramind_v1_base", pretrained=pretrained, modalities=["S2L2A", "S1GRD", "DEM"], merge_method="mean")
            dims = list(self.encoder.out_channels)
            self.heads = nn.ModuleDict()
            for t in tasks:
                torch.manual_seed(1000 * seed + 100 + TASKS.index(t))
                self.heads[t] = (Labels(dims[-1], N_OUT[t]) if t == "ben" else
                                 Level([3 * d for d in dims] if t == "kurosiwo" and form == "concat" else dims, "upernet", N_OUT[t]))

        def features(self, t: str, x: dict):
            f = self.encoder(x)
            n = {"pastis": 7, "kurosiwo": 3}.get(t)
            if n is None:
                return f
            f = [q.view(-1, n, *q.shape[1:]) for q in f]                      # sample, date, place, channel
            if t == "kurosiwo" and form == "concat":
                return [q.transpose(1, 2).flatten(2) for q in f]
            return [q.mean(1) for q in f]

        def forward(self, t: str, x: dict, head: str | None = None):
            s = NATIVE.get(t)
            return self.heads[head or t](self.features(t, x), s and (s, s))

    load = torch.load
    torch.load = functools.partial(load, mmap=True)                           # map the released file, do not copy it
    try:
        m = Four()
    finally:
        torch.load = load
    torch.set_float32_matmul_precision("highest")                             # importing terratorch lowers it
    torch.backends.cudnn.allow_tf32 = False
    return m


def loss_of(t: str, o, y, reduction: str = "mean"):
    import torch.nn.functional as F
    if t == "ben":
        return F.binary_cross_entropy_with_logits(o.float(), y.float(), reduction=reduction)
    return F.cross_entropy(o.float(), y.long(), ignore_index=19 if t == "pastis" else -100, reduction=reduction)


def net_hash(m, only: str = "all") -> str:
    """only: "trained" for the weights an update can change, "averages" for the batch norms' running averages, which move on every forward pass."""
    h, w = hashlib.sha256(), {k for k, _ in m.named_parameters()}
    for k, v in sorted(m.state_dict().items()):
        if only != "all" and (k in w) != (only == "trained"):
            continue
        h.update(k.encode()), h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def factor(u: int, n: int = U) -> float:
    w, f = (WARM, FLAT_TO) if n == U else (1, max(1, n * FLAT_TO // U))
    return u / w if u < w else min(1.0, max(0.0, (n - u) / (n - f)))


# ------------------------------------------------------------------------------------------------- the scores
def val_batches(t: str, rows, wrong=None):
    """Batches of views of whole samples, in order. wrong: the rows whose images are shown instead."""
    from eo.maps import tiling
    n = {"ben": 64, "cloudsen12": 4, "pastis": 8, "kurosiwo": 16}[t]
    cut = [(y, x) for y, x, _ in tiling.plan("cloudsen12", 512)] if t == "cloudsen12" else [(0, 0)]
    for r in ((rows if wrong is None else wrong)[i:i + n] for i in range(0, len(rows), n)):
        yield {t: [(q, 0, y, x) for q in r for y, x in cut]}


def probs(t: str, o):
    import torch
    return torch.sigmoid(o.float()) if t == "ben" else torch.softmax(o.float(), 1)


def turn_back(t: str, p, k: int):
    """eo.geobench.s2.dihedral undone on maps; BEN's labels have no direction."""
    import torch
    return p if t == "ben" else torch.rot90(p.flip(-1) if k >= 4 else p, -(k % 4), dims=(-2, -1))


def classes_of(t: str, p):
    """Class probabilities of whole samples -> class maps on the scored grid (CloudSen12: the tile, from its nine crops)."""
    from eo.maps import tiling
    if t == "cloudsen12":
        p = tiling.stitch(p, tiling.plan("cloudsen12", 512), 512)
    return p.argmax(1)


def result(t: str, r: dict) -> float:
    """The task's score, in points, from per-sample results."""
    if t == "ben":
        from eo.eval.ben import f1_macro_tm
        return 100 * f1_macro_tm(r["y"], r["p"] > 0.5)["macro_f1"]
    import torch
    from eo.maps.scoring import Confusion
    c = Confusion(20 if t == "pastis" else 4, 19 if t == "pastis" else None)
    c.cm = torch.from_numpy(r["cm"].sum(0).reshape(-1).astype(np.int64))
    return 100 * c.result()["mIoU"]


def evaluate(m, D: Data, tasks, dev, amp, only: int | None = None, wrong: bool = False, logits=None, turns: int = 1, undo=turn_back) -> dict:
    """{task: {"loss", "score", per-sample results}} over a split. logits: a stand-in for the network (gates). turns 8: the probabilities of the
    eight dihedral turns, each turned back, are averaged (no loss then)."""
    import torch
    from eo.geobench.s2 import dihedral
    m is not None and m.eval()
    out = {}
    with torch.no_grad():
        for t in tasks:
            rows = D.rows[t][:only]
            truth = val_batches(t, rows)
            s, n, P, Y, CM = 0.0, 0, [], [], []
            images = D.stream(val_batches(t, rows, np.roll(rows, max(1, len(rows) // 2)) if wrong else None))
            labels = D.stream(truth) if wrong else None
            tiles = iter(range(0, len(rows), 4))
            for b in images:
                x, y = b[t]
                if wrong:
                    y = next(labels)[t][1]
                y = y.to(dev)
                x = x.to(dev)
                x = x.int() if x.dtype == torch.uint16 else x                 # torch cannot flip 16-bit counts

                def net(x):
                    with amp():
                        return m(t, standard(t, x)) if logits is None else logits(t, x, y)
                if turns == 1:
                    o = net(x)
                    s += float(loss_of(t, o, y, "sum"))
                    p = probs(t, o)
                else:
                    p = sum(undo(t, probs(t, net(dihedral(x, k))), k) for k in range(turns)) / turns
                n += y.numel() if t != "pastis" else int((y != 19).sum())
                if t == "ben":
                    P.append(p.cpu().numpy()), Y.append(y.cpu().numpy())
                    continue
                q = classes_of(t, p)
                if t == "cloudsen12":
                    i = next(tiles)
                    y = torch.from_numpy(np.stack([D.y[t].read(D.at[t][int(r)]) for r in rows[i:i + 4]])).to(dev)
                c = 20 if t == "pastis" else 4
                k = torch.arange(len(y), device=dev).view(-1, 1, 1) * c * c + y.long() * c + q
                cm = torch.bincount(k.flatten(), minlength=len(y) * c * c).view(-1, c, c).cpu().numpy().astype(np.int32)
                if t == "pastis":
                    cm[:, 19] = 0                                             # void is not scored
                CM.append(cm)
            r = {"p": np.concatenate(P), "y": np.concatenate(Y)} if t == "ben" else {"cm": np.concatenate(CM)}
            out[t] = {"loss": s / n if turns == 1 else None, "score": result(t, r), "rows": rows, **r}
    return out


# -------------------------------------------------------------------------------------------------- one run
def run_name(tasks: str, lr: float, seed: int, form: str, smoke=None) -> str:
    f = f"_{form}" if tasks in ("all", "kurosiwo") else ""
    return f"{'shared' if tasks == 'all' else 'alone_' + tasks}{f}_lr{lr:g}_s{seed}" + (f"_{smoke}" if smoke else "")


def card(expect: str) -> str:
    import torch
    n = torch.cuda.get_device_name(0)
    if torch.cuda.device_count() != 1 or expect not in n:
        raise SystemExit(f"the card is {n!r} ({torch.cuda.device_count()} visible), not one {expect!r}")
    return n


def cmd_train(a) -> int:
    import torch
    dev = "cpu" if a.smoke == "cpu" else "cuda"
    gpu = "cpu" if dev == "cpu" else card(a.expect_gpu)
    tasks = TASKS if a.tasks == "all" else (a.tasks,)
    weight = a.weights or {t: 1 / len(tasks) for t in tasks}
    form = a.form if "kurosiwo" in tasks else "mean"
    rd = RUNS / run_name(a.tasks, a.lr, a.seed, a.form, a.smoke)
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "done.json").exists():
        print("done already")
        return 0
    n_up, at, few, only = {None: (U, EVAL_AT, None, None), "cost": (60, (60,), None, None)}.get(a.smoke, (4, (2, 4), 2, 2))      # cost: real updates
    X, T, V = Examples(a.seed), Data("train", tasks), Data("val", tasks)
    m = build(tasks, a.seed, form)
    init, first = net_hash(m), {k: net_hash(v, "trained") for k, v in (("encoder", m.encoder), *m.heads.items())}
    m.to(dev)
    ps = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(ps, lr=a.lr, weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda")
    S = {"update": 0, "val_loss": {}, "val_score": {}, "train_loss": {}, "best": None, "skipped": 0, "seconds": 0.0, "eval_seconds": 0.0,
         "wait_seconds": 0.0, "seen": {t: hashlib.sha256().hexdigest() for t in tasks}}
    cfg = {"tasks": a.tasks, "lr": a.lr, "seed": a.seed, "form": form, "weights": weight, "smoke": a.smoke, "plan": X.sha}
    ck = rd / "last.pt"
    if ck.exists():
        z = torch.load(ck, map_location=dev, weights_only=False)
        if z["init"] != init or z["code"] != CODE or z["cfg"] != cfg:
            raise SystemExit("last.pt is another start's, setting's or version's")
        m.load_state_dict(z["model"]), opt.load_state_dict(z["opt"]), scaler.load_state_dict(z["scaler"])
        S = z["S"]
        del z
        print(f"resumed after update {S['update']}", flush=True)
    chunk = lambda t, u: X.at(t, u)[:few]
    batches = ({t: [view(e) for e in chunk(t, u)] for t in tasks} for u in range(S["update"], n_up))
    bad, diverged, t0, tot, cnt = 0, None, time.time(), {t: 0.0 for t in tasks}, 0
    stream = T.stream(batches)
    for u in range(S["update"], n_up):
        w0 = time.time()
        b = next(stream)
        S["wait_seconds"] += time.time() - w0
        for g in opt.param_groups:
            g["lr"] = a.lr * factor(u, n_up)
        opt.zero_grad(set_to_none=True)
        ls = {}
        for t in tasks:
            S["seen"][t] = hashlib.sha256((S["seen"][t] + hashlib.sha256(chunk(t, u).tobytes()).hexdigest()).encode()).hexdigest()
            m.train()
            torch.manual_seed(a.seed * 10 ** 6 + 10 * u + TASKS.index(t))      # dropout: the same alone, shared and after a resume
            x, y = (q.to(dev, non_blocking=True) for q in b[t])
            with amp():
                o = m(t, standard(t, x), a.miswire if a.miswire and t == a.miswire_from else None)
            l = loss_of(t, o, y)
            ls[t] = float(l.detach())
            if weight[t]:                                                     # task by task: the largest task sets the memory
                scaler.scale(l * weight[t]).backward()
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(ps, CLIP))
        scaler.step(opt)
        scaler.update()
        ok = all(map(math.isfinite, ls.values()))
        S["skipped"] += int(not math.isfinite(gn))
        bad = 0 if ok and math.isfinite(gn) else bad + 1
        if ok:
            tot, cnt = {t: tot[t] + ls[t] for t in tasks}, cnt + 1
        if bad >= 30:                                                         # the scaler's own skips are single updates
            diverged = {"update": u}
            break
        if u + 1 in at:
            e0 = time.time()
            r = evaluate(m, V, tasks, dev, amp, only)
            n, ce = u + 1, float(np.mean([v["loss"] for v in r.values()]))
            S["update"], S["val_loss"][n], S["val_score"][n] = n, {t: v["loss"] for t, v in r.items()}, {t: v["score"] for t, v in r.items()}
            S["train_loss"][n] = {t: v / max(cnt, 1) for t, v in tot.items()}
            if not math.isfinite(ce):
                diverged = {"update": u, "where": "validation"}
                break
            if S["best"] is None or ce < S["best"]["loss"]:
                S["best"] = {"update": n, "loss": ce, "score": S["val_score"][n]}
                torch.save(m.state_dict(), rd / "best.tmp")
                os.replace(rd / "best.tmp", rd / f"best_u{n}.pt")
            S["eval_seconds"] += time.time() - e0
            S["seconds"] += time.time() - t0
            t0 = time.time()
            print(f"update {n}: " + " | ".join(f"{t} train {S['train_loss'][n][t]:.4f} val {S['val_loss'][n][t]:.4f} score {S['val_score'][n][t]:.1f}" for t in tasks)
                  + f" | lowest loss at {S['best']['update']}, lr x{factor(u, n_up):.3f}, skipped {S['skipped']}, waited for data {S['wait_seconds']:.0f} s of {S['seconds']:.0f}", flush=True)
            tot, cnt = {t: 0.0 for t in tasks}, 0
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "S": S, "init": init, "code": CODE, "cfg": cfg}, rd / "last.tmp")
            os.replace(rd / "last.tmp", ck)
            for p in rd.glob("best_u*.pt"):                                   # this run's own earlier bests
                if p.name != f"best_u{S['best']['update']}.pt":
                    p.unlink()
            if a.die_after == n:
                os._exit(9)
    r = {"run": rd.name, "cfg": cfg, "when": now(), "gpu": gpu, "code_sha256": CODE, "init_sha256": init, "diverged": diverged, "updates": n_up,
         "moved": {k: net_hash(v, "trained") != first[k] for k, v in (("encoder", m.encoder), *m.heads.items())},
         "parts": {k: {w: net_hash(v, w) for w in ("trained", "averages")} for k, v in (("encoder", m.encoder), *m.heads.items())}, **S}
    if not diverged:
        torch.save(m.state_dict(), rd / "final.tmp")
        os.replace(rd / "final.tmp", rd / "final.pt")
        r["final_sha256"], bf = net_hash(m), rd / f"best_u{S['best']['update']}.pt"
        for name, f in (("final", rd / "final.pt"), ("lowest_loss", bf)):
            m.load_state_dict(torch.load(f, map_location=dev))
            few_end = 64 if a.smoke == "cost" else only                       # the timing run times one whole validation, above
            own, other = evaluate(m, V, tasks, dev, amp, few_end), evaluate(m, V, tasks, dev, amp, few_end, wrong=True)
            want = S["val_score"][n_up] if name == "final" else S["best"]["score"]
            r[name] = {"file": f.name, "sha256": sha(f), "val_score": {t: v["score"] for t, v in own.items()}, "val_loss": {t: v["loss"] for t, v in own.items()},
                       "other_sample": {t: v["score"] for t, v in other.items()}, "reread_ok": all(abs(own[t]["score"] - want[t]) < 0.1 for t in tasks),
                       "images_matter": {t: other[t]["score"] < 0.75 * own[t]["score"] for t in tasks}}
            np.savez_compressed(rd / f"val_{name}.npz", **{f"{t}_{k}": v[k] for t, v in own.items() for k in ("rows", "p", "y", "cm") if k in v})
    if a.smoke == "cost" and not diverged:
        h, f = (evaluate(m, V, tasks, dev, q, 64) for q in (amp, lambda: torch.autocast("cuda", enabled=False)))
        r["half_against_full_precision"] = {t: abs(h[t]["loss"] / f[t]["loss"] - 1) for t in tasks}
        r["hours_a_run"] = round((U * (S["seconds"] - S["eval_seconds"]) / n_up + (EVALS + 4) * S["eval_seconds"]) / 3600, 2)
    r["card_memory_GB"] = None if dev == "cpu" else round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
    put(rd / "done.json", r)
    if ck.exists():
        ck.unlink()                                                           # 1.6 GB of our own optimizer state, no longer needed
    print(json.dumps({"run": r["run"], "diverged": diverged, **{n: {k: r[n][k] for k in ("val_score", "other_sample", "reread_ok")} for n in ("final", "lowest_loss") if n in r},
                      "seconds": round(S["seconds"]), "card_memory_GB": r["card_memory_GB"]}), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------- the choice rule
def decide(done: dict, margin: float = MARGIN) -> dict:
    """done: {(tasks, lr, seed, form): validation score in points}: for a single-task run its score at its lowest-loss save, for the shared
    run the mean of its four at its last save; a diverged run is -1. Returns the runs that may start now, or a stop, or the end."""
    ready, pick, note = [], {}, []

    def grid(t, form):
        k = lambda lr: (t, lr, 42, form)
        lrs = list(GRID)
        todo = [k(x) for x in lrs if k(x) not in done]
        if todo:
            ready.extend(todo)
            return None
        best = max(lrs, key=lambda x: done[k(x)])
        if best in (lrs[0], lrs[-1]):                                         # once, a factor of 2 beyond the end
            far = best / 2 if best == lrs[0] else best * 2
            if k(far) not in done:
                ready.append(k(far))
                return None
            best = max((*lrs, far), key=lambda x: done[k(x)])
            if best == far:
                note.append(f"{t}: the chosen rate is the extended end of the grid")
        return best
    for t in TASKS:
        pick[t] = grid(t, "mean")
    for t, v in GB2.items():
        if pick[t] is not None and done[(t, pick[t], 42, "mean")] < v - 5:
            return {"stop": f"{t} alone reads {done[(t, pick[t], 42, 'mean')]:.1f} on validation, under {v - 5:.1f}: look at the harness before going on", "pick": pick}
    form = None
    if pick["kurosiwo"] is not None:
        k = ("kurosiwo", pick["kurosiwo"], 42, "concat")
        if k not in done:
            ready.append(k)
        else:
            form = "concat" if done[k] - done[(*k[:3], "mean")] > margin else "mean"
    if form:
        pick["all"] = grid("all", form)
    for s in SEEDS[1:]:
        for t in (*TASKS, "all"):
            if pick.get(t) is not None and (t not in ("kurosiwo", "all") or form):
                k = (t, pick[t], s, form if t in ("kurosiwo", "all") else "mean")
                k in done or ready.append(k)
    lost = [k for k in done if done[k] == -1 and k[2] != 42]                  # the rate was chosen on seed 42; such a run has no weights to test
    lost += [k for k in ((t, pick.get(t), 42, form if t in ("kurosiwo", "all") else "mean") for t in (*TASKS, "all")) if done.get(k) == -1]
    if lost:
        return {"stop": f"diverged at the chosen setting: {lost}; stop and ask", "pick": pick}
    return {"ready": ready, "pick": pick, "form": form, "note": note, "end": not ready and form is not None and pick.get("all") is not None}


def finished() -> dict:
    out = {}
    for f in sorted(RUNS.glob("*/done.json")):
        d = json.loads(f.read_text())
        c = d["cfg"]
        if c["smoke"]:
            continue
        if d["code_sha256"] != CODE:
            raise SystemExit(f"{f.parent.name} was made by another version of this script")
        v = -1.0 if d["diverged"] else (float(np.mean(list(d["final"]["val_score"].values()))) if c["tasks"] == "all" else d["lowest_loss"]["val_score"][c["tasks"]])
        out[(c["tasks"], c["lr"], c["seed"], c["form"])] = v
    return out


def chosen(d: dict) -> list:
    """The 15 runs that may touch test: five networks at their chosen settings, three seeds. d: decide()'s end."""
    if not d.get("end"):
        raise SystemExit("some runs are missing: the test split is read once, for every arm")
    return [run_name(t, d["pick"][t], s, d["form"] if t in ("kurosiwo", "all") else "mean") for t in (*TASKS, "all") for s in SEEDS]


def faults(run: str, d: dict) -> list:
    """What disqualifies a chosen run: a save that does not read back its stored score, or scores that do not need their own image."""
    return [f"{run}, {n}: {w}" for n in ("final", "lowest_loss") for w, bad in (("does not read back its score", not d[n]["reread_ok"]),
            ("another sample's image reads too well on " + ", ".join(t for t, v in d[n]["images_matter"].items() if not v), not all(d[n]["images_matter"].values()))) if bad]


def sound(names: list) -> None:
    f = [x for n in names for x in faults(n, json.loads((RUNS / n / "done.json").read_text()))]
    if f:
        raise SystemExit("not read; stop and ask: " + "; ".join(f))


def untrained(shared: dict, alone: dict) -> list:
    """The page's rule: tasks where the shared run stays more than 5 points under TerraMind-B alone on validation at every rate.
    shared: {rate: {task: score}}, alone: {task: score}, both at seed 42."""
    return [t for t in TASKS if all(v[t] < alone[t] - 5 for v in shared.values())]


def cmd_chosen(a) -> int:
    print("\n".join(chosen(decide(finished()))))
    return 0


def cmd_next(a) -> int:
    r = decide(finished())
    put(OUT / "next.json", {"when": now(), **r})
    for t, lr, s, f in r.get("ready", []):
        print(f"--tasks {t} --lr {lr:g} --seed {s} --form {f}")
    if "stop" in r:
        print("STOP " + r["stop"])
        return 3
    if r["end"]:
        print("END")
    return 0


# ------------------------------------------------------------------------------------------------- the final read's inputs
def cmd_predict(a) -> int:
    import torch
    if a.split == "test":
        g = OUT / "GO_TEST"
        if not g.exists() or CODE not in g.read_text():
            raise SystemExit("the test split needs its own go, with this script's hash")
        names = chosen(decide(finished()))
        if a.run not in names:
            raise SystemExit(f"{a.run} is not one of the chosen runs: only those may touch test")
        sound(names)
        OPEN["test"] = True
    gpu = "cpu" if a.expect_gpu == "none" else card(a.expect_gpu)
    dev = "cpu" if a.expect_gpu == "none" else "cuda"
    amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda")
    rd = RUNS / a.run
    d = json.loads((rd / "done.json").read_text())
    tasks = TASKS if d["cfg"]["tasks"] == "all" else (d["cfg"]["tasks"],)
    D, m = Data(a.split, tasks), build(tasks, d["cfg"]["seed"], d["cfg"]["form"], pretrained=False).to(dev)
    out = {"run": a.run, "split": a.split, "when": now(), "gpu": gpu, "code_sha256": CODE}
    for name in ("final", "lowest_loss"):
        f = rd / d[name]["file"]
        if sha(f) != d[name]["sha256"]:
            raise SystemExit(f"{f} is not the run's file")
        m.load_state_dict(torch.load(f, map_location=dev))
        r = evaluate(m, D, tasks, dev, amp, 2 if d["cfg"]["smoke"] else None)
        out[name] = {t: v["score"] for t, v in r.items()}
        np.savez_compressed(rd / f"{a.split}_{name}{'_again' if a.split == 'val' else ''}.npz", **{f"{t}_{k}": v[k] for t, v in r.items() for k in ("rows", "p", "y", "cm") if k in v})
        if a.split == "val" and max(abs(out[name][t] - d[name]["val_score"][t]) for t in tasks) > 0.1:
            raise SystemExit(f"{name}: validation does not give back the stored score")
        if name == "final" and tasks == TASKS:                                # beside, decides nothing: the shared run with its 8 turns averaged
            r = evaluate(m, D, tasks, dev, amp, 2 if d["cfg"]["smoke"] else None, turns=8)
            out["final_turns"] = {t: v["score"] for t, v in r.items()}
            np.savez_compressed(rd / f"{a.split}_final_turns.npz", **{f"{t}_{k}": v[k] for t, v in r.items() for k in ("rows", "p", "y", "cm") if k in v})
    put(rd / f"{a.split}_scores.json", out)
    print(json.dumps(out))
    return 0


# ------------------------------------------------------------------------------------------------- the final read
STORED = Path("/data/enric/reports/paper_c/thread1/c15t/read/read.json")
SAY = {"BEN": "TerraMind-B saw S2 in every example and no date; ours saw S2 in about two thirds of them, with the date",
       "PASTIS": "TerraMind-B's seven dates are averaged, joining them is untested, and it is not told the dates; it trains on 4 examples an update, "
                 "against 16 in GEO-Bench-2, so its decoder's batch norm sees 4 values at the coarsest pooling",
       "KuroSiwo": "TerraMind-B's three dates are {form}, the better form on validation"}


def welch(groups) -> tuple:
    """groups: [(sign, values)]: the signed sum of the means with its 95% interval (Welch-Satterthwaite)."""
    from scipy.stats import t as T
    d = sum(g * np.mean(v) for g, v in groups)
    q = [(g * g * np.var(v, ddof=1) / len(v), len(v) - 1) for g, v in groups]
    var = sum(a for a, _ in q)
    h = 0.0 if var == 0 else float(T.ppf(0.975, var ** 2 / sum(a * a / b for a, b in q)) * math.sqrt(var))
    return float(d), float(d - h), float(d + h)


def over_tasks(groups_by_task) -> tuple:
    """The mean over the tasks of such sums; the tasks' seeds are independent draws of noise, as in the page's power note."""
    k = len(groups_by_task)
    return welch([(g / k, v) for gs in groups_by_task for g, v in gs])


def q1_word(lo: float, hi: float) -> str:
    return "pays more" if hi < -1 else "pays less" if lo > 1 else "the same" if lo > -1 and hi < 1 else "not settled"


def q1_side(lo: float, hi: float) -> str:
    """The verdict with the side it lies on, for a number in brackets."""
    return q1_word(lo, hi) + (", TerraMind-B loses less" if lo > 0 else ", TerraMind-B loses more" if hi < 0 else ", 0 inside")


def q1_text(d: float, lo: float, hi: float) -> str:
    """The page's sentence. Above 0: TerraMind-B loses less by sharing than we do."""
    x, w = f"{d:+.2f} points over the four tasks [{lo:+.2f}, {hi:+.2f}]", q1_word(lo, hi)
    if w == "pays more":
        return f"Sharing costs TerraMind-B more than it costs our decoder: {x}."
    if w == "pays less":
        return f"TerraMind-B shares as well as or better than our decoder: {x}."
    if w == "the same":
        return f"Sharing costs both models about the same, within 1 point: {x}" + ("; TerraMind-B loses less." if lo > 0 else "; our decoder loses less." if hi < 0 else ".")
    if lo > 0 or hi < 0:
        return f"Sharing costs TerraMind-B {'less' if lo > 0 else 'more'} than it costs our decoder: {x}. Three seeds do not settle whether by more than 1 point."
    return f"Whether sharing costs TerraMind-B more or less than it costs us is not settled by three seeds: {x}."


PUBLISHED = {"ben": 75.61, "cloudsen12": 62.00, "pastis": 42.20, "kurosiwo": 67.90}
NAME = {"ben": "BEN", "cloudsen12": "CloudSen12", "pastis": "PASTIS", "kurosiwo": "KuroSiwo"}
VOTES = "ours votes over many samples and views, TerraMind-B is read once"
NOT_DONE = ("What TerraMind-B does not do in this form, whatever the numbers: with these decoders it writes no images and no dates (its generative path is separate from them), "
            "and each new task gets a new decoder, 12 million weights for a map task{joined}, where ours adds only vocabulary rows.")


def q2_word(x) -> str:
    return "is ahead of our one model" if x[1] > 0 else "is behind our one model" if x[2] < 0 else "and our one model: no difference found"


def reading(TS, TA, M, S, form: str = "mean", turned: dict | None = None, lost=()) -> dict:
    """{task: {save: [a score per seed]}} for TS and TA, {task: [a score per seed]} for M1' and S. turned: {task: [TS's scores with its 8
    turns averaged]}. lost: the tasks the shared run did not learn (untrained)."""
    f = lambda x: f"{x[0]:+.2f} points [{x[1]:+.2f}, {x[2]:+.2f}]"
    main, beside = ("final", "lowest_loss"), ("lowest_loss", "final")
    dod = lambda t, sv: [(1, TS[t][sv[0]]), (-1, TA[t][sv[1]]), (-1, M[t]), (1, S[t])]
    a, b = (over_tasks([dod(t, sv) for t in TASKS]) for sv in (main, beside))
    half = (a[2] - a[1]) / 2
    w = q1_word(a[1], a[2])
    text = [q1_text(*a)]
    text.append(f"With the two saves exchanged it reads {f(b)} ({q1_side(b[1], b[2])})" + ("; the choice of save moves it by more than the interval's half-width." if abs(a[0] - b[0]) > half else "."))
    keep = [t for t in TASKS if t not in lost]
    less = over_tasks([dod(t, main) for t in keep]) if lost and keep else None
    if lost:
        text.append(f"The shared TerraMind-B does not learn {' and '.join(NAME[t] for t in lost)}: on validation it stays more than 5 points under TerraMind-B alone at every rate."
                    + (f" Without {'it' if len(lost) == 1 else 'them'} the first number reads {f(less)} ({q1_side(less[1], less[2])})." if less else ""))
    bar = lambda A: [float(np.mean(v)) for v in zip(*A)]                      # one number a training: its four scores averaged first
    once = welch([(1, bar([TS[t]["final"] for t in TASKS])), (-1, bar([M[t] for t in TASKS])), *((-1 / len(TASKS), TA[t]["lowest_loss"]) for t in TASKS), *((1 / len(TASKS), S[t]) for t in TASKS)])
    text.append(f"With each shared run's four scores averaged first, since they come from one training, it reads {f(once)} ({q1_side(once[1], once[2])}; beside, decides nothing).")
    q2 = {t: welch([(1, TS[t]["final"]), (-1, M[t])]) for t in TASKS}
    q2t = {t: welch([(1, turned[t]), (-1, M[t])]) for t in TASKS} if turned else {}
    miss = {t: float(np.mean(TA[t]["lowest_loss"])) - PUBLISHED[t] for t in TASKS}
    off = [t for t in ("ben", "cloudsen12") if miss[t] < -3]
    text.append("TerraMind-B alone (UPerNet decoder) minus its published test score (U-Net decoder): " + ", ".join(f"{NAME[t]} {miss[t]:+.1f}" for t in TASKS) + ".")
    flips = lambda x, y: f"; with TerraMind-B's 8 turns averaged it {q2_word(y)}, {f(y)}" if q2_word(x) != q2_word(y) else ""
    for t in TASKS:
        x, q = q2[t], "; ".join(filter(None, (VOTES, SAY.get(NAME[t], "").format(form="joined in date order" if form == "concat" else "averaged"))))
        line = (f"{NAME[t]}: no claim; TerraMind-B alone is {-miss[t]:.1f} points under its published score, so the harness may be the reason. The shared TerraMind-B minus ours: {f(x)}"
                if t in off else f"{NAME[t]}: the shared TerraMind-B {q2_word(x)}, {f(x)}{flips(x, q2t[t]) if q2t else ''}")
        text.append(f"{line} ({q}).")
    whole, wt = (over_tasks([[(1, v[t]), (-1, M[t])] for t in TASKS]) if v else None for v in ({t: TS[t]["final"] for t in TASKS}, turned))
    text.append(f"Mean of the four, shared TerraMind-B minus our one model: {f(whole)}{flips(whole, wt) if wt else ''} ({VOTES})" + (f"; not a claim, because of {' and '.join(NAME[t] for t in off)}." if off else "."))
    if lost and keep:
        text.append(f"Without {' and '.join(NAME[t] for t in lost)}: {f(over_tasks([[(1, TS[t]['final']), (-1, M[t])] for t in keep]))} ({VOTES}).")
    text.append(NOT_DONE.format(joined=" (39 million for KuroSiwo's joined dates)" if form == "concat" else ""))
    text.append("Intervals are 95% over the seeds; the test samples' own intervals stand beside in the record.")
    return {"q1": a, "q1_word": w, "q1_saves_exchanged": b, "q1_saves_exchanged_word": q1_word(b[1], b[2]), "q1_by_task": {t: welch(dod(t, main)) for t in TASKS},
            "cost_of_sharing_terramind": {t: welch([(1, TS[t]["final"]), (-1, TA[t]["lowest_loss"])]) for t in TASKS}, "cost_of_sharing_ours": {t: welch([(1, M[t]), (-1, S[t])]) for t in TASKS},
            "q1_without_the_untrained": less, "q1_each_shared_run_averaged_first": once, "untrained": list(lost), "q2": q2, "q2_mean": whole, "q2_eight_turns": q2t, "q2_mean_eight_turns": wt, "alone_minus_published": miss, "no_q2_claim": off, "text": text}


def boot(files, t: str, n: int = 1000) -> list:
    """95% interval of the seeds' mean score over resampled test samples (the same draw for every seed)."""
    rs = [{k: f[f"{t}_{k}"] for k in (("p", "y") if t == "ben" else ("cm",))} for f in files]
    g, N = np.random.default_rng(0), len(next(iter(rs[0].values())))
    v = []
    for _ in range(n):
        i = g.integers(0, N, N)
        v.append(np.mean([result(t, {k: x[i] for k, x in r.items()}) for r in rs]))
    return [float(q) for q in np.percentile(v, (2.5, 97.5))]


def cmd_read(a) -> int:
    f = OUT / f"read_{a.split}.json"
    if a.split == "test" and f.exists():
        raise SystemExit(f"{f} exists: the test is read once")
    d = decide(finished())
    sound(chosen(d))
    stored = json.loads(STORED.read_text())["cells"]
    ours = {k: {t: (stored["ben_S2"]["rows"] if t == "ben" else stored[t]["rows"]["headline"])[k]["all"]["values"] for t in TASKS} for k in ("s", "m")}
    run = lambda t, s: RUNS / run_name(t, d["pick"][t], s, d["form"] if t in ("kurosiwo", "all") else "mean")
    P, bounds = {"TS": {}, "TA": {}}, {}
    for arm in P:
        for t in TASKS:
            P[arm][t] = {}
            for sv in ("final", "lowest_loss"):
                fs = [np.load(run("all" if arm == "TS" else t, s) / f"{a.split}_{sv}.npz") for s in SEEDS]
                P[arm][t][sv] = [result(t, {k: z[f"{t}_{k}"] for k in (("p", "y") if t == "ben" else ("cm",))}) for z in fs]
                bounds[f"{arm} {t} {sv}"] = boot(fs, t)
    turned = {}
    for t in TASKS:
        fs = [np.load(run("all", s) / f"{a.split}_final_turns.npz") for s in SEEDS]
        turned[t] = [result(t, {k: z[f"{t}_{k}"] for k in (("p", "y") if t == "ben" else ("cm",))}) for z in fs]
    ck = lambda p: json.loads((p / "done.json").read_text())
    rates = {k[1]: ck(RUNS / run_name(*k))["final"]["val_score"] for k, v in finished().items() if k[0] == "all" and k[2] == 42 and v >= 0}
    lost = untrained(rates, {t: ck(run(t, 42))["lowest_loss"]["val_score"][t] for t in TASKS})
    P["TS, 8 turns"] = turned
    r = {"when": now(), "code_sha256": CODE, "split": a.split, "pick": d["pick"], "form": d["form"], "note": d["note"], "scores": P, "sample_intervals": bounds, "ours": ours, **reading(P["TS"], P["TA"], ours["m"], ours["s"], d["form"], turned, lost)}
    put(f, r)
    print("\n".join(r["text"]))
    return 0


# ------------------------------------------------------------------------------------------------- the gates
def tiny(tag: str, *args, weights=None, seed=42, tasks="all", die=0, miswire=None) -> dict:
    """A 4-update CPU run in its own process and folder, two examples a task. Returns done.json, with the saved hashes."""
    import shutil
    import subprocess
    d = OUT / "gate_runs" / tag                                               # the gates' own scratch folder
    if d.exists():
        shutil.rmtree(d)
    env = {**os.environ, "TMFT4_OUT": str(d), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "3"), "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [sys.executable, __file__, "train", "--tasks", tasks, "--lr", "1e-3", "--seed", str(seed), "--form", "concat", "--smoke", "cpu"]
    if weights:
        cmd += ["--weights", json.dumps(weights)]
    if miswire:
        cmd += ["--miswire-from", miswire[0], "--miswire", miswire[1]]
    if die:
        z = subprocess.run(cmd + ["--die-after", str(die)], env=env, capture_output=True, text=True)
        assert z.returncode == 9, z.stderr[-1500:]
    z = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert z.returncode == 0, z.stderr[-1500:]
    r = json.loads(next(d.glob("runs/*/done.json")).read_text())
    r["resumed"] = "resumed after" in z.stdout
    for f in d.glob("runs/*/*.pt"):                                           # 0.5 GB each, this gate's own
        if tag != "shared":
            f.unlink()
    return r


def g1():
    """Every task, four training views and two validation samples."""
    import torch
    from eo.geobench import benv2 as B, kurosiwo as K, s2 as G
    X, D = Examples(42), Data("train")
    err, ctl = {}, {}
    for t in TASKS:
        es = [view(X.p[t][i]) for i in (0, 1, 777, 5000)]
        x = torch.from_numpy(np.stack([D.item(t, *e)[0] for e in es]))
        got = standard(t, x)
        raw = np.stack([np.moveaxis(D.x[t].read(D.at[t][r], y, y + 224)[:, q:q + 224], -1, 0) if t == "cloudsen12" else D.x[t].read(D.at[t][r]) for r, _, y, q in es])
        turned = np.stack([G.dihedral(a, e[1]) for a, e in zip(raw, es)])
        if t == "ben":
            ref = {"S2L2A": B.s2_input(turned, "cpu")}
        elif t == "cloudsen12":
            ref = {"S2L2A": G.cloudsen12_input(np.concatenate([turned, turned[:, :2]], 1), "cpu")[0]}
        elif t == "pastis":
            ref = {"S2L2A": G.pastis_input(turned.reshape(-1, 10, 128, 128), G.CHOSEN_IMPUTATION, "cpu")}
        else:
            ref = {"S1GRD": K.encoder_input(turned[:, 1:].reshape(-1, 2, 224, 224), "S1GRD")[0], "DEM": K.encoder_input(turned[:, :1], "DEM")[0].repeat_interleave(3, 0)}
        err[t] = max(float((got[k] - ref[k]).abs().max()) for k in ref)
        ctl[t] = min(float((a - b).abs().max()) for k in ref for a, b in zip(got[k].roll(len(got[k]) // len(es), 0).chunk(len(es)), ref[k].chunk(len(es))))
    return {"ok": max(err.values()) < 1e-4, "ctrl": min(ctl.values()) > 0.01, "largest_difference": err, "next_sample": ctl}


def g2():
    """The tokens M1' read (stored, made on a card), from these inputs, for the views the plan names."""
    import pandas as pd
    import torch
    from eo.terramesh_tok import tokenizers as TK
    torch.set_float32_matmul_precision("highest")
    geo = Path("/data/enric/data/geobench2")
    X, D, share, ctl = Examples(42), Data("train"), {}, {}
    for t in TASKS:
        es = X.p[t][[3, 9001]]
        tok = geo.parent / "geobench2_tta/benv2/tok" if t == "ben" else geo / t / "tok"
        if t != "ben":
            ix = pd.read_parquet(tok / "inputs.parquet")
            frames = {"pastis": [f"p7_{j}" for j in range(7)], "kurosiwo": ["dem", "pre_1", "pre_2", "post"]}.get(t)
        for turn, into in ((0, share), (1, ctl)):
            for e in es:
                r, k, y0, x0 = view(e)
                q = standard(t, torch.from_numpy(D.item(t, r, (k + turn) % 8, y0, x0)[0][None]))
                if t == "ben":
                    rows = [int(e[COLS.index("view")])]
                else:
                    w = ix[ix.view == int(e[COLS.index("view")])]
                    rows = w.row.tolist() if frames is None else w.set_index("frame").row.loc[frames].tolist()
                for mod, im in q.items():
                    take = rows[1:] if mod == "S1GRD" else rows[:1] if mod == "DEM" else rows
                    im = im[:1] if mod == "DEM" else im
                    want = np.stack([np.load(tok / f"{mod}_tok224/tokens.npy", mmap_mode="r")[i] for i in take]).astype(np.int64).reshape(-1)
                    got = TK.encode(TK.build(mod, "cpu"), im).reshape(-1).numpy()
                    into.setdefault(f"{t} {mod}", []).append(float((got == want).mean()))
    m, c = ({k: round(float(np.mean(v)), 4) for k, v in x.items()} for x in (share, ctl))
    return {"ok": min(m.values()) >= 0.98, "ctrl": max(c.values()) < 0.6, "same_tokens": m, "one_turn_further": c}


def g3():
    import torch
    from terramind_ft import CKPT
    z = torch.load(CKPT, map_location="cpu", mmap=True, weights_only=True)
    a, b, c = build(TASKS, 42, "concat"), build(("pastis",), 42), build(("pastis",), 43)
    names = [k for k, _ in a.encoder.named_parameters()]
    equal = lambda m: {k for k, v in m.encoder.state_dict().items() if k in z and v.shape == z[k].shape and torch.equal(v, z[k])} & set(names)
    n, r = equal(a), equal(build(("ben",), 42, pretrained=False))
    h = lambda m: net_hash(m.heads["pastis"])
    return {"ok": n == set(names) and any("sen1grd" in k for k in n) and any("dem" in k for k in n) and h(a) == h(b), "ctrl": len(r) < 0.1 * len(names) and h(b) != h(c),
            "parameters": len(names), "equal": len(n), "not_equal": sorted(set(names) - n)[:6], "fresh_equal": len(r),
            "parameters_M": {k: round(sum(p.numel() for p in v.parameters()) / 1e6, 2) for k, v in (("encoder", a.encoder), *a.heads.items())}}


def g4():
    q = 0.25
    zero = tiny("zero", weights={"ben": q, "cloudsen12": q, "pastis": 0, "kurosiwo": q})
    crossed = tiny("crossed", weights={"ben": q, "cloudsen12": q, "pastis": 0, "kurosiwo": q}, miswire=("cloudsen12", "pastis"))
    one = tiny("one", weights={"ben": 0, "cloudsen12": 0, "pastis": 1, "kurosiwo": 0})
    alone, other = tiny("alone", tasks="pastis"), tiny("alone43", tasks="pastis", seed=43)
    want = {"encoder": True, "ben": True, "cloudsen12": True, "pastis": False, "kurosiwo": True}
    L = lambda r: [r["train_loss"][k]["pastis"] for k in ("2", "4")] + [r["val_loss"]["4"]["pastis"]]
    only = {**dict.fromkeys(want, False), "encoder": True, "pastis": True}
    same = lambda a, b: {k: {w: a["parts"][k][w] == b["parts"][k][w] for w in ("trained", "averages")} for k in ("encoder", "pastis")}
    eq, no = same(one, alone), same(other, alone)
    return {"ok": zero["moved"] == want and one["moved"] == only and L(one) == L(alone) and all(all(v.values()) for v in eq.values()),
            "ctrl": crossed["moved"]["pastis"] and not crossed["moved"]["cloudsen12"] and L(other) != L(alone) and not no["encoder"]["trained"] and not any(no["pastis"].values()), "moved": zero["moved"], "crossed": crossed["moved"],
            "moved_with_one_weight": one["moved"], "one_weight_equals_alone": eq, "another_seed_equals_alone": no, "shared_with_one_weight": L(one), "alone": L(alone)}


def g5():
    import torch
    from eo.maps.scoring import torchmetrics_miou
    D = Data("val")
    hot = lambda t, y, n: torch.nn.functional.one_hot(y.long().clamp(max=n - 1), n).permute(0, 3, 1, 2).float() * 30
    true = lambda t, x, y: (y.float() * 60 - 30) if t == "ben" else hot(t, y, N_OUT[t])
    amp = lambda: torch.autocast("cpu", enabled=False)
    a = evaluate(None, D, TASKS, "cpu", amp, 24, logits=true)
    turned = lambda t, x, y: hot(t, y.view(-1, 9, 224, 224).roll(1, 1).flatten(0, 1), 4)
    c = evaluate(None, D, ("cloudsen12",), "cpu", amp, 24, logits=turned)["cloudsen12"]["score"]
    g = torch.Generator().manual_seed(0)
    keep = {}

    def rand(t, x, y):
        o = torch.randn(len(y), N_OUT[t], *y.shape[1:], generator=g) + hot(t, y, N_OUT[t]) / 15
        keep.setdefault(t, []).append(classes_of(t, probs(t, o)))
        return o
    maps = ("cloudsen12", "pastis", "kurosiwo")
    r = evaluate(None, D, maps, "cpu", amp, 24, logits=rand)
    pick = {"ben": (3, 5), "cloudsen12": (3, 5), "pastis": (0, 3), "kurosiwo": (2, 3)}      # a network without a direction: each pixel's classes from its own values

    def plain(t, x, y):
        a, b = ((x[:, 0, k] if t == "pastis" else x[:, k]).float() for k in pick[t])
        a, b = (torch.nan_to_num((v - torch.nanmean(v)) / (3 if t == "kurosiwo" else 1000)) for v in (a, b))
        o = torch.stack([(a * (i % 5 - 2) + b * (i % 3 - 1)) for i in range(N_OUT[t])], 1)
        return o.mean((-2, -1)) if t == "ben" else o
    one, eight = (evaluate(None, D, TASKS, "cpu", amp, 8, logits=plain, turns=k) for k in (1, 8))
    bad = evaluate(None, D, maps, "cpu", amp, 8, logits=plain, turns=8, undo=lambda t, p, k: p)
    same = lambda u, v, t: float(np.abs(u[t]["p"] - v[t]["p"]).max()) if t == "ben" else float(np.abs(u[t]["cm"] - v[t]["cm"]).sum() / u[t]["cm"].sum())
    tt, tc = {t: same(one, eight, t) for t in TASKS}, {t: same(one, bad, t) for t in maps}
    gt = {t: np.stack([D.y[t].read(i) for i in range(24)]) for t in maps}
    tm = {t: 100 * torchmetrics_miou(gt[t], torch.cat(keep[t]).numpy(), 20 if t == "pastis" else 4, 19 if t == "pastis" else None) for t in maps}
    present = float((a["ben"]["y"].sum(0) > 0).mean() * 100)                  # a label no sample has scores 0 in the leaderboard's F1
    return {"ok": all(abs(a[t]["score"] - 100) < 1e-6 for t in maps) and abs(a["ben"]["score"] - present) < 1e-6 and all(abs(r[t]["score"] - tm[t]) < 1e-3 for t in maps)
            and max(tt.values()) < 1e-3, "ctrl": c < 95 and min(tc.values()) > 0.01, "eight_turns_moved": tt, "eight_turns_not_turned_back_moved": tc, "true": {t: a[t]["score"] for t in TASKS}, "ben_labels_present": present, "random": {t: [r[t]["score"], tm[t]] for t in maps}, "crops_in_another_order": c}


def g6():
    mean = lambda t, **k: {(t, lr, 42, "mean"): v for lr, v in zip(GRID, k["v"])}
    base = {**mean("ben", v=(72, 74, 73)), **mean("cloudsen12", v=(60, 62, 61)), **mean("pastis", v=(40, 42, 41))}
    ku = mean("kurosiwo", v=(65, 67, 66))
    k5 = lambda f: ("kurosiwo", 5e-5, 42, f)
    sh = {("all", lr, 42, "mean"): v for lr, v in zip(GRID, (60, 61, 60))}
    n = lambda d, **k: decide(d, **k)
    ends = {(t, 5e-5, s, "mean"): 50 for t in (*TASKS, "all") for s in (43, 44)}
    got = {"start": len(n({})["ready"]), "edge": [x for x in n({**base, **mean("kurosiwo", v=(65, 66, 67))})["ready"] if x[0] == "kurosiwo"],
           "form asked": [x for x in n({**base, **ku})["ready"] if x[2] == 42], "tie keeps the mean": n({**base, **ku, k5("concat"): 67.4})["form"],
           "concat wins": n({**base, **ku, k5("concat"): 67.6})["form"], "floor": "stop" in n({**base, **mean("ben", v=(60, 70.5, 60))}),
           "shared waits for the form": any(x[0] == "all" for x in n({**base, **ku})["ready"]), "seeds": len(n({**base, **ku, k5("concat"): 60, **sh})["ready"]),
           "end": n({**base, **ku, k5("concat"): 60, **sh, **ends})["end"], "far end wins": n({**base, **ku, ("pastis", 1e-4, 42, "mean"): 45, ("pastis", 2e-4, 42, "mean"): 46})["pick"]["pastis"],
           "a chosen run diverged": "stop" in n({**base, **ku, k5("concat"): 60, **sh, ("pastis", 5e-5, 43, "mean"): -1}), "another rate diverged": "stop" in n({**base, **ku, ("ben", 1e-4, 42, "mean"): -1})}
    want = {"start": 12, "edge": [("kurosiwo", 2e-4, 42, "mean")], "form asked": [k5("concat")], "tie keeps the mean": "mean", "concat wins": "concat", "floor": True,
            "shared waits for the form": False, "seeds": 10, "end": True, "far end wins": 2e-4, "a chosen run diverged": True, "another rate diverged": False}
    return {"ok": got == want, "ctrl": n({**base, **ku, k5("concat"): 67.4}, margin=0.0)["form"] == "concat", "got": got, "differ": [k for k in want if got[k] != want[k]]}


def g7():
    a, b, c = tiny("shared"), tiny("resumed", die=2), tiny("seed43", seed=43)
    return {"ok": a["final_sha256"] == b["final_sha256"] and b["resumed"] and not a["resumed"] and a["seen"] == b["seen"], "ctrl": a["final_sha256"] != c["final_sha256"],
            "val": a["val_score"], "reread": [a[k]["reread_ok"] for k in ("final", "lowest_loss")]}


def g8():
    def shut(p):
        try:
            open(p).close()
        except TestSplit:
            return True
        except FileNotFoundError:
            return False
        return False
    bad = ["/data/enric/data/geobench2/cloudsen12/geobench_cloudsen12.tortilla", f"{PACK}_test/ben_test_x.npy", str(PACK / "pastis_test_y.npy"), "/data/enric/data/geobench2_test/pastis/x"]
    refused = False
    try:
        Data("test")
    except TestSplit:
        refused = True
    k5 = lambda t, f="mean": {(t, lr, 42, f): v for lr, v in zip(GRID, (73, 75, 74))}
    done = {k: v for t in (*TASKS, "all") for k, v in k5(t).items()} | {("kurosiwo", 5e-5, 42, "concat"): 70} | {(t, 5e-5, s, "mean"): 75 for t in (*TASKS, "all") for s in (43, 44)}
    may, runs = chosen(decide(done)), [run_name(*k) for k in done]
    early = False
    try:
        chosen(decide({k: v for k, v in done.items() if k[2] != 44}))
    except SystemExit:
        early = True
    rejected = [x for x in runs if x not in may]
    return {"ok": all(map(shut, bad)) and refused and early and len(may) == len(set(may)) == 15 and set(may) <= set(runs) and len(rejected) == 11 and not any("lr5e-05" in x and "concat" not in x for x in rejected),
            "ctrl": not shut(PACK / "ben_val_y.npy"), "may_touch_test": may, "never": rejected}


def g9():
    X = Examples(42)
    L = {n: np.load(OUT / "lists" / f"{n}_s42.npz") for n in ("all", *TASKS)}
    o = np.load(OUT / "lists" / "all_s43.npz")
    same = {t: np.array_equal(L["all"][t], L[t][t]) for t in TASKS}
    d = json.loads(next((OUT / "gate_runs/shared/runs").glob("*/done.json")).read_text())       # G7's run: the first two examples of 4 updates

    def seen(z, t):
        h = hashlib.sha256().hexdigest()
        for u in range(4):
            v = z[t][z[t][:, 0] == u][:2, 1:].astype(np.int64)
            h = hashlib.sha256((h + hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()).encode()).hexdigest()
        return h
    n = {t: len(L[t][t]) for t in TASKS}
    return {"ok": all(same.values()) and n == EXPOSURE and all(seen(L["all"], t) == d["seen"][t] for t in TASKS) and all(np.array_equal(L[t][t][:, 1:], X.p[t]) for t in TASKS),
            "ctrl": all(seen(o, t) != d["seen"][t] for t in TASKS) and not any(np.array_equal(L["all"][t], o[t]) for t in TASKS), "examples": n}


def g10():
    j = np.array([-.3, 0, .3])
    S = {t: list(60 + np.tile(j, 2)[:5]) for t in TASKS}
    M = {t: list(np.array(S[t]) - .8) for t in TASKS}

    def go(cost, ta=None, sign=1, noise=1.0, other=None, turned=None, lost=(), form="concat"):
        TA = {t: {"lowest_loss": list((ta or {}).get(t, 70) + noise * j), "final": list((ta or {}).get(t, 70) - .1 + noise * j)} for t in TASKS}
        TS = {t: {"final": list(np.array(TA[t]["lowest_loss"]) + sign * cost), "lowest_loss": list(np.array(TA[t]["lowest_loss"]) + sign * (cost if other is None else other))} for t in TASKS}
        return reading(TS, TA, M, S, form, {t: list(np.array(TS[t]["final"]) + (turned or {}).get(t, 0)) for t in TASKS}, lost)
    line = lambda x, k: next(q for q in x["text"] if q.startswith(k))
    fine = {"ben": 74}
    ok = {n: {"reread_ok": True, "images_matter": {"ben": True}} for n in ("final", "lowest_loss")}
    cases = {"pays more": go(-4), "the same": go(-.8), "pays less": go(2), "not settled": go(-2, noise=4), "near the bar": go(-1.9), "saves differ": go(-.8, other=-4), "harness off": go(-.8, ta={"ben": 71}),
             "harness fine": go(-.8, ta=fine), "behind": go(-.8, ta=fine | {"pastis": 45}), "no difference": go(-.8, ta=fine | {"pastis": 60}),
             "turns move ahead": go(-.8, ta=fine | {"pastis": 60}, turned={"pastis": 3}), "turns change nothing": go(-.8, ta=fine, turned={"pastis": 1}), "a task not learned": go(-.8, lost=("pastis",)),
             "dates averaged": go(0, form="mean")}
    x = cases
    got = {**{k: x[k]["q1_word"] for k in ("pays more", "the same", "pays less", "not settled", "near the bar")}, "saves differ": "more than the interval" in x["saves differ"]["text"][1],
           "saves agree": "more than the interval" in x["the same"]["text"][1], "harness off": (x["harness off"]["no_q2_claim"], "no claim" in line(x["harness off"], "BEN"), "not a claim" in line(x["harness off"], "Mean of")),
           "harness fine": (x["harness fine"]["no_q2_claim"], "is ahead" in line(x["harness fine"], "BEN")), "behind": "is behind" in line(x["behind"], "PASTIS"),
           "no difference": "no difference found" in line(x["no difference"], "PASTIS"), "turns move ahead": "8 turns averaged it is ahead" in line(x["turns move ahead"], "PASTIS"),
           "turns change nothing": any("8 turns" in q for q in x["turns change nothing"]["text"]), "a task not learned": sum("ithout" in q for q in x["a task not learned"]["text"]),
           "all learned": sum("ithout" in q for q in x["the same"]["text"]), "votes named": all(sum(VOTES in q for q in v["text"]) >= 5 for v in x.values()),
           "what it does not do": all(any(q.startswith("What TerraMind-B does not do") for q in v["text"]) for v in x.values()), "joined": "joined in date order" in line(x["the same"], "KuroSiwo"),
           "averaged": "dates are averaged" in line(x["dates averaged"], "KuroSiwo"), "averaged first": abs(x["the same"]["q1_each_shared_run_averaged_first"][0] - x["the same"]["q1"][0]) < 1e-9,
           "untrained": untrained({2e-5: dict.fromkeys(TASKS, 60) | {"ben": 71}, 5e-5: dict.fromkeys(TASKS, 60) | {"pastis": 66}}, dict.fromkeys(TASKS, 70)),
           "sentences": [q1_text((lo + hi) / 2, lo, hi).replace(f"{(lo + hi) / 2:+.2f} points over the four tasks [{lo:+.2f}, {hi:+.2f}]", "X")
                         for lo, hi in ((-1.5, -.3), (.2, 1.5), (-.9, -.1), (.1, .9), (-1.2, .3), (-.5, .5), (-3, -1.1), (1.1, 3), (-2, 2))],
           "faults": [len(faults("r", ok)), len(faults("r", ok | {"final": {"reread_ok": False, "images_matter": {"ben": True}}})), len(faults("r", ok | {"lowest_loss": {"reread_ok": True, "images_matter": {"ben": False}}}))]}
    want = {"pays more": "pays more", "the same": "the same", "pays less": "pays less", "not settled": "not settled", "near the bar": "not settled", "saves differ": True, "saves agree": False,
            "harness off": (["ben"], True, True), "harness fine": ([], True), "behind": True, "no difference": True, "turns move ahead": True, "turns change nothing": False, "a task not learned": 2, "all learned": 0,
            "votes named": True, "what it does not do": True, "joined": True, "averaged": True, "averaged first": True, "untrained": ["cloudsen12", "kurosiwo"], "faults": [0, 1, 1],
            "sentences": ["Sharing costs TerraMind-B more than it costs our decoder: X. Three seeds do not settle whether by more than 1 point.",
                          "Sharing costs TerraMind-B less than it costs our decoder: X. Three seeds do not settle whether by more than 1 point.",
                          "Sharing costs both models about the same, within 1 point: X; our decoder loses less.", "Sharing costs both models about the same, within 1 point: X; TerraMind-B loses less.",
                          "Whether sharing costs TerraMind-B more or less than it costs us is not settled by three seeds: X.", "Sharing costs both models about the same, within 1 point: X.",
                          "Sharing costs TerraMind-B more than it costs our decoder: X.", "TerraMind-B shares as well as or better than our decoder: X.",
                          "Whether sharing costs TerraMind-B more or less than it costs us is not settled by three seeds: X."]}
    return {"ok": got == want, "ctrl": go(-4, sign=-1)["q1_word"] != "pays more", "got": got, "differ": [k for k in want if got[k] != want[k]], "texts": {k: v["text"] for k, v in cases.items()}}


GATES = {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5, "G6": g6, "G7": g7, "G8": g8, "G9": g9, "G10": g10}


def cmd_gate(a) -> int:
    f = OUT / "gate.json"
    r = json.loads(f.read_text()) if f.exists() else {}
    if r.get("code_sha256") != CODE:
        r = {"code_sha256": CODE}
    for k in a.only or GATES:
        t0 = time.time()
        r[k] = GATES[k]()
        r[k]["seconds"] = round(time.time() - t0)
        put(f, r)
        print(k, json.dumps(r[k], default=float), flush=True)
    ok = all(r.get(k, {}).get("ok") and r[k]["ctrl"] for k in GATES)
    print("ALL PASS" if ok else "NOT ALL PASS: " + " ".join(k for k in GATES if not (r.get(k, {}).get("ok") and r[k]["ctrl"])))
    return 0 if ok or a.only else 1


def main() -> int:
    p = argparse.ArgumentParser()
    q = p.add_subparsers(dest="cmd", required=True)
    s = q.add_parser("lists")
    s.add_argument("--seed", type=int, required=True)
    s = q.add_parser("train")
    s.add_argument("--tasks", choices=("all", *TASKS), required=True)
    s.add_argument("--lr", type=float, required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--form", choices=("mean", "concat"), default="mean")
    s.add_argument("--smoke", choices=("cpu", "gpu", "cost"))
    s.add_argument("--expect-gpu", default="none")
    s.add_argument("--weights", type=json.loads, help="gates only")
    s.add_argument("--miswire-from", help="gates only")
    s.add_argument("--miswire", help="gates only")
    s.add_argument("--die-after", type=int, default=0)
    q.add_parser("next")
    s = q.add_parser("gate")
    s.add_argument("--only", nargs="+", choices=sorted(GATES))
    q.add_parser("chosen")
    s = q.add_parser("read")
    s.add_argument("--split", choices=("val", "test"), default="test")
    s = q.add_parser("predict")
    s.add_argument("--run", required=True)
    s.add_argument("--split", choices=("val", "test"), required=True)
    s.add_argument("--expect-gpu", required=True)
    a = p.parse_args()
    if a.cmd == "train" and not a.smoke and (a.weights or a.miswire):
        raise SystemExit("weights and miswire are the gates'")
    return {"lists": cmd_lists, "train": cmd_train, "next": cmd_next, "gate": cmd_gate, "read": cmd_read, "chosen": cmd_chosen, "predict": cmd_predict}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
