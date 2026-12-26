#!/usr/bin/env python
"""Paper C, C16.TK: TerraMind-B alone on each of the one model's four tasks, reading our stored tokens instead of pixels. `mor` env.

The rules are in docs/plans/paper_c_c16_scaling.md, "C16.TK" and its change of 26 Dec, evening (BEN's F1 in two averages; the order of
the runs). This is C16.T's TA with only the input changed. It imports terramind_four.py (frozen, sha256 b86432a8...), does not edit it,
and replaces four of that module's names:
    Data      the stored tokens M1' read for each view, as stored (already turned and cut, so neither again), and TA's own labels
    standard  token ids -> TerraMind-B's token inputs tok_sen2l2a@224, tok_sen1grd@224 and tok_dem@224, dates side by side as TA's
    build     TA's network, its encoder rebuilt on the token inputs (the released tables; the tokenizers removed)
    decide    TK's own choice: no shared run, and no floor from the published scores. terramind_four's rule() calls it once per average
The average of BEN's F1 that leads is TA's file, <TA's out>/BEN_SCORE: one decision for both tests.
Everything else (examples, updates, decoders and their first weights, schedule, loss, saves, scores) is terramind_four's own code.
Commands:
    train   --tasks T --lr --seed [--form]   one single-task run, resumable (terramind_four.cmd_train)
    next | chosen                             TK's own rate grid and KuroSiwo form (no shared run, no GEO-Bench-2 floor)
    gate    [--only T1 ...]                   T1-T11 below, CPU
    predict --run R --split val|test          test needs GO_TEST naming this code, and passes T4' first
    read    [--split val]                     the final read, after TA's read_test.json (val: a rehearsal on stand-ins)

GATES, each with a control that must fail
T1  from the trainer's own stream, each example's tokens are the stored rows of the plan's view, unturned and uncut; every training
    draw's lookup returns the plan's view (controls: the next turn's lookup; the stored tokens turned once more)
T2  TA's standardized input for a draw, through TerraMind's tokenizers, gives TK's tokens at >= 98% for each task and each input
    (control: one turn further, or the next val sample, < 60%)
T3  TK's labels are TA's, crop and turn included (control: one turn further; BEN: the next sample)
T4  every val sample at turn 0 (CloudSen12: its nine crops) has exactly one stored view of the val split (control: a training
    sample asked as val is refused)
T4' (in predict, on test) every test view's sample is a row of TA's test pack, one to one and in order (control: one row off)
T5  the token encoder equals the released file in every tensor, the three tables included (control: a fresh one); each decoder
    starts as TA's at the same seed (control: another seed)
T6  KuroSiwo: each S1 date sits beside its own sample's DEM, in TA's order; PASTIS: the seven frames in date order (controls: the
    dates shuffled; the frames reversed)
T7  a 4-update CPU run through the frozen trainer: stopped and resumed ends where an uninterrupted one does, and it sees the plan's
    examples (controls: another seed; another seed's list)
T8  the choice rule on made-up tables, BEN in one and in two averages (controls: another margin changes KuroSiwo's form; a rule that
    starts what either average asks for starts BEN's runs before the decision)
T9  test is shut: TK's test data and the test token roots refuse to open, and only the 12 chosen runs may touch test (control: val)
T10 the read's words on made-up scores, every outcome, S's decodes changing a word, BEN in its other average (control: the sign of C turned)
T11 recomputing the encoder's activations in the backward pass changes one update by < 1e-6 (control: another batch)
T12 training is the accepted version's (74559535 on 0d2f55fb): what `train` reaches differs only in the lines that replace the rule, and
    short runs of both versions end on the same weights (controls: three planted changes; another seed)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT_TK = Path(os.environ.get("TMFT4TK_OUT", "/data/enric/reports/paper_c/thread1/tm_shared/tmft4_tok"))
os.environ["TMFT4_OUT"] = str(OUT_TK)                                         # before the import: its OUT and RUNS are TK's
sys.path[:0] = [str(REPO), str(REPO / "eo"), str(HERE)]

import numpy as np                                                            # noqa: E402
import terramind_four as F                                                    # noqa: E402

FROZEN = "b86432a84f50b20ea71393167dbf2170028e46da8f3ff82c1da9e768fa4b766c"
if F.CODE != FROZEN:
    raise SystemExit(f"terramind_four.py is {F.CODE[:12]}, not the frozen {FROZEN[:12]}")
ME = F.sha(__file__)
CODE = f"{FROZEN[:16]}+{ME}"
F.CODE = CODE                                                                 # last.pt, done.json and finished() name both files
TA_OUT = Path(os.environ.get("TA4_OUT", "/data/enric/reports/paper_c/thread1/tm_shared/tmft4"))
F.LEAD = TA_OUT / "BEN_SCORE"                                                 # one decision for both tests
F.ACCEPTED = {}                                                               # no run of an earlier version counts here: there is none
GEO = Path(os.environ.get("TK_GEO", "/data/enric/data/geobench2"))
GEO_TEST = Path(os.environ.get("TK_GEO_TEST", "/data/enric/data/geobench2_test"))
BEN_TOK = Path(os.environ.get("TK_BEN", "/data/enric/data/geobench2_tta/benv2/tok")) / "S2L2A_tok224" / "tokens.npy"
BEN_INDEX = Path(os.environ.get("TK_BEN_INDEX", "/data/enric/data/geobench2/benv2/tok/index.parquet"))
TASKS, SEEDS, GRID = F.TASKS, F.SEEDS, F.GRID
FRAMES = {"ben": ("s2",), "cloudsen12": ("s2",), "pastis": tuple(f"p7_{j}" for j in range(7)), "kurosiwo": ("dem", "pre_1", "pre_2", "post")}
TOK = {"S2L2A": "tok_sen2l2a@224", "S1GRD": "tok_sen1grd@224", "DEM": "tok_dem@224"}
mod_of = lambda t, f: "DEM" if f == "dem" else "S1GRD" if t == "kurosiwo" else "S2L2A"
Data0, standard0, build0 = F.Data, F.standard, F.build                       # TA's own, for the gates


# --------------------------------------------------------------------------------------------------- the tokens
def tok_root(t: str, split: str) -> Path:
    return (GEO_TEST if split == "test" else GEO) / t / "tok"


def token_files(t: str, split: str) -> dict:
    if t == "ben":
        return {"S2L2A": BEN_TOK}
    return {m: tok_root(t, split) / f"{m}_tok224" / "tokens.npy" for m in {mod_of(t, f) for f in FRAMES[t]}}


def index(t: str, split: str):
    """({(sample, turn, y0, x0): view} over the split's views (turn 0 only outside train), {view: [input row per frame]})."""
    import pandas as pd
    if t == "ben":
        return None, None
    d = tok_root(t, split)
    v = pd.read_parquet(d / "views.parquet")
    v = v[(v.split == split) & ((v.k == 0) if split != "train" else True)]
    key = {}
    for s, k, y, x, w in zip(v.sample_idx.to_numpy(), v.k.to_numpy(), v.y0.to_numpy(), v.x0.to_numpy(), v.view.to_numpy()):
        q = (int(s), int(k), int(y), int(x))
        if q in key:
            raise SystemExit(f"{t} {split}: two views for {q}")
        key[q] = int(w)
    x = pd.read_parquet(d / "inputs.parquet")
    x = x[x.view.isin(v.view)]
    if t == "cloudsen12":
        rows = {int(w): [int(r)] for w, r in zip(x.view.to_numpy(), x.row.to_numpy())}
    else:
        p = x.pivot(index="view", columns="frame", values="row")[list(FRAMES[t])]
        rows = {int(w): [int(r) for r in q] for w, q in zip(p.index, p.to_numpy())}
    if set(rows) != set(key.values()):
        raise SystemExit(f"{t} {split}: views without inputs")
    return key, rows


class TokData(Data0):
    """TA's Data (labels and rows, the test split shut), with each view's stored tokens in place of its image."""

    def __init__(self, split: str, tasks=TASKS):
        super().__init__(split, tasks)                                        # refuses test before the go
        self.split = split
        self.key, self.rows_of, self.tok = {}, {}, {}
        if "ben" in tasks:
            import pandas as pd
            s = pd.read_parquet(BEN_INDEX).split.to_numpy()
            if not (s[self.rows["ben"]] == split).all():
                raise SystemExit(f"ben: a {split} row of the pack is not {split} in the token index")
        for t in tasks:
            self.key[t], self.rows_of[t] = index(t, split)
            self.tok[t] = {m: F.Array(p) for m, p in token_files(t, split).items()}
        if split != "train":                                                  # every sample has its view(s), of this split
            from eo.maps import tiling
            for t in tasks:
                for r in self.rows[t]:
                    for y, x, _ in (tiling.plan(t, 512) if t == "cloudsen12" else [(0, 0, 0)]):
                        self.view(t, int(r), 0, y, x)

    def view(self, t: str, row: int, k: int = 0, y0: int = 0, x0: int = 0) -> int:
        row, k, y0, x0 = int(row), int(k), int(y0), int(x0)
        if row not in self.at[t]:
            raise KeyError(f"{t} row {row} is not a {self.split} row")
        if t == "ben":
            if not (0 <= k < 8 and y0 == x0 == 0 and (self.split == "train" or k == 0)):
                raise KeyError((t, row, k, y0, x0))
            return 8 * row + k
        return self.key[t][(row, k, y0, x0)]

    def tokens(self, t: str, view: int) -> np.ndarray:
        rows = [view] if t == "ben" else self.rows_of[t][view]
        return np.stack([self.tok[t][mod_of(t, f)].read(r) for f, r in zip(FRAMES[t], rows)]).astype(np.int64).reshape(len(rows), 14, 14)

    def label(self, t: str, row: int, k: int = 0, y0: int = 0, x0: int = 0) -> np.ndarray:
        """As TA's Data.item cuts and turns it."""
        from eo.geobench.s2 import dihedral
        i = self.at[t][int(row)]
        if t == "ben":
            return self.y[t].read(i)
        if t == "cloudsen12":
            y0, x0 = int(y0), int(x0)
            return dihedral(self.y[t].read(i, y0, y0 + 224)[:, x0:x0 + 224], int(k))
        return dihedral(self.y[t].read(i), int(k))

    def item(self, t: str, row: int, k: int = 0, y0: int = 0, x0: int = 0):
        return self.tokens(t, self.view(t, row, k, y0, x0)), self.label(t, row, k, y0, x0)


def standard_tk(t: str, x):
    """(n, frames, 14, 14) ids -> the encoder's inputs, in TA's order: sample-major, then date (TA's `standard`)."""
    x = x.long()
    if t in ("ben", "cloudsen12"):
        return {TOK["S2L2A"]: x[:, 0]}
    if t == "pastis":
        return {TOK["S2L2A"]: x.flatten(0, 1)}
    return {TOK["S1GRD"]: x[:, 1:].flatten(0, 1), TOK["DEM"]: x[:, 0].repeat_interleave(3, 0)}


RECOMPUTE = {"on": False}


def recompute(m) -> None:
    """The encoder's blocks recompute their activations in the backward pass. Dropout is 0, so the arithmetic is the same (T11)."""
    import torch
    from torch.utils.checkpoint import checkpoint
    for b in m.encoder.encoder:
        f = b.forward
        b.forward = (lambda f: lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else f(*a, **k))(f)


def build_tk(tasks, seed: int, form: str = "mean", pretrained: bool = True):
    """TA's network (decoders seeded by task and seed alone, as TA's), its encoder rebuilt on the token inputs."""
    import functools
    import torch
    from terratorch.registry import BACKBONE_REGISTRY as B
    m = build0(tasks, seed, form, pretrained=False)
    load = torch.load
    torch.load = functools.partial(load, mmap=True)
    try:
        e = B.build("terramind_v1_base", pretrained=pretrained, modalities=list(TOK.values()), merge_method="mean")
    finally:
        torch.load = load
    e.tokenizer = torch.nn.ModuleDict()                                       # else terratorch tries to encode the ids it is given
    m.encoder = e
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if RECOMPUTE["on"]:
        recompute(m)
    return m


F.Data, F.standard, F.build = TokData, standard_tk, build_tk


# ------------------------------------------------------------------------------------------------- the choice rule
def decide(done: dict, margin: float = F.MARGIN, avg: str = "micro") -> dict:
    """terramind_four.decide without the shared run and without GEO-Bench-2's floor, which is all that avg would change there: BEN's scores in `done` are
    already in it. Called through F.rule, once per average."""
    ready, pick, note = [], {}, []

    def grid(t, form):
        k = lambda lr: (t, lr, 42, form)
        lrs = list(GRID)
        todo = [k(x) for x in lrs if k(x) not in done]
        if todo:
            ready.extend(todo)
            return None
        best = max(lrs, key=lambda x: done[k(x)])
        if best in (lrs[0], lrs[-1]):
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
    form = None
    if pick["kurosiwo"] is not None:
        k = ("kurosiwo", pick["kurosiwo"], 42, "concat")
        if k not in done:
            ready.append(k)
        else:
            form = "concat" if done[k] - done[(*k[:3], "mean")] > margin else "mean"
    for s in SEEDS[1:]:
        for t in TASKS:
            if pick[t] is not None and (t != "kurosiwo" or form):
                k = (t, pick[t], s, form if t == "kurosiwo" else "mean")
                k in done or ready.append(k)
    lost = [k for k in done if done[k] == -1 and k[2] != 42]
    lost += [k for k in ((t, pick.get(t), 42, form if t == "kurosiwo" else "mean") for t in TASKS) if done.get(k) == -1]
    if lost:
        return {"stop": f"diverged at the chosen setting: {lost}; stop and ask", "pick": pick}
    return {"ready": sorted(ready, key=F.turn), "pick": pick, "form": form, "note": note, "end": not ready and form is not None and all(pick[t] is not None for t in TASKS)}


F.decide = decide


def chosen(d: dict) -> list:
    """The 12 runs that may touch test: four tasks at TK's chosen settings, three seeds. d: F.rule()'s end."""
    if not d.get("end"):
        raise SystemExit("some runs are missing, or BEN's score is not decided: the test split is read once, for every arm")
    return [F.run_name(t, d["pick"][t], s, d["form"] if t == "kurosiwo" else "mean") for t in TASKS for s in SEEDS]


def cmd_chosen(a) -> int:
    print("\n".join(chosen(F.rule(F.finished(), F.lead()))))
    return 0


def cmd_train(a) -> int:
    RECOMPUTE["on"] = a.recompute
    r = F.cmd_train(a)
    f = F.RUNS / F.run_name(a.tasks, a.lr, a.seed, a.form, a.smoke) / "done.json"
    if f.exists():
        d = json.loads(f.read_text())
        d["tk"] = {"code": CODE, "this_script_sha256": ME, "recompute": a.recompute, "input": "stored tokens"}
        F.put(f, d)
    return r


# ------------------------------------------------------------------------------------------------- test
def test_rows(D, t: str, shift: int = 0) -> bool:
    """T4': the test token root's views at turn 0 are TA's test pack rows, one to one and in order (shift: the control)."""
    import pandas as pd
    rows = np.asarray(D.rows[t]) + shift
    if t == "ben":
        s = pd.read_parquet(BEN_INDEX).split.to_numpy()
        return bool(rows.max() < len(s) and (s[rows] == "test").all() and len(rows) == len(np.flatnonzero(s == "test")) and (np.flatnonzero(s == "test") == rows).all())
    v = pd.read_parquet(tok_root(t, "test") / "views.parquet")
    v = v[(v.split == "test") & (v.k == 0)]
    first = v.sample_idx.drop_duplicates().to_numpy()                          # in the root's own order
    return bool(len(first) == len(rows) and (np.sort(first) == rows).all() and (first == rows).all())


def cmd_predict(a) -> int:
    import torch
    if a.split == "test":
        g = OUT_TK / "GO_TEST"
        if not g.exists() or CODE not in g.read_text():
            raise SystemExit("the test split needs its own go, with this code's hash")
        names = chosen(F.rule(F.finished(), F.lead()))
        if a.run not in names:
            raise SystemExit(f"{a.run} is not one of the chosen runs: only those may touch test")
        F.sound(names)
        F.OPEN["test"] = True
    gpu = "cpu" if a.expect_gpu == "none" else F.card(a.expect_gpu)
    dev = "cpu" if a.expect_gpu == "none" else "cuda"
    amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda")
    rd = F.RUNS / a.run
    d = json.loads((rd / "done.json").read_text())
    tasks = (d["cfg"]["tasks"],)
    D = TokData(a.split, tasks)
    if a.split == "test":
        bad = [t for t in tasks if not test_rows(D, t)]
        if bad or any(test_rows(D, t, 1) for t in tasks):
            raise SystemExit(f"T4': the test tokens' samples are not TA's test rows: {bad or 'the control passed'}")
    m = build_tk(tasks, d["cfg"]["seed"], d["cfg"]["form"], pretrained=False).to(dev)
    out = {"run": a.run, "split": a.split, "when": F.now(), "gpu": gpu, "code_sha256": CODE, "t4_test_rows": a.split == "test"}
    for name in ("final", "lowest_loss"):
        f = rd / d[name]["file"]
        if F.sha(f) != d[name]["sha256"]:
            raise SystemExit(f"{f} is not the run's file")
        m.load_state_dict(torch.load(f, map_location=dev))
        r = F.evaluate(m, D, tasks, dev, amp, 2 if d["cfg"]["smoke"] else None)
        out[name] = {t: v["score"] for t, v in r.items()}
        np.savez_compressed(rd / f"{a.split}_{name}{'_again' if a.split == 'val' else ''}.npz", **{f"{t}_{k}": v[k] for t, v in r.items() for k in ("rows", "p", "y", "cm") if k in v})
        if a.split == "val" and max(abs(out[name][t] - d[name]["val_score"][t]) for t in tasks) > 0.1:
            raise SystemExit(f"{name}: validation does not give back the stored score")
    F.put(rd / f"{a.split}_scores.json", out)
    print(json.dumps(out))
    return 0


# ------------------------------------------------------------------------------------------------- the final read
DECODES = (("headline", "headline"), ("plain", "without the class-frequency correction"), ("k8_plain", "with 8 plain samples"))
DIFFERS = {
    "all": ["on the map tasks ours votes over many samples and views, corrected for class frequency; on BEN it is 64 samples of one view; TerraMind-B is read once",
            "TK is TerraMind-B (120.35M with its token tables), trained end to end; S trains rank-16 adapters and its new rows on our frozen 153M body",
            "TerraMind-B was pretrained to read these tokens, ours on TerraMesh's token sequences",
            "TK's rate is searched on each task's val; S's recipes are each task's chosen configuration from A2's and A4's searches on val",
            "TK trains on M1′'s examples, S on its own single-task schedule"],
    "maps": "S writes its map as map tokens and decodes them, while TerraMind-B's UPerNet writes classes on the native grid, so R includes our map tokenizer's cost on the output side",
    "ben": "S saw S1 in part of its training examples and is read with S2 only, and is told the acquisition date; TerraMind-B sees S2 in every example and no date",
    "pastis": "S is told the dates and TerraMind-B is not; TerraMind-B averages the seven dates and trains on 4 examples an update",
    "kurosiwo": "TerraMind-B's dates are {tk} for TK ({same})"}
C_IS = "C is what reading our tokens costs TerraMind-B through three pretrained token tables in place of its pixel projection: not what our tokenizers lose in general, nor what pixels would give our own model"
NO_CLAIM = ("TerraMind-B alone is more than 3 points under its published score on this task, so the harness may be the reason, and R and D, the comparisons with "
            "our specialist, are no claims here.")
fmt = lambda x: f"{x[0]:+.2f} points [{x[1]:+.2f}, {x[2]:+.2f}]"
listed = lambda x: ", ".join(x[:-1]) + (" and " if x[1:] else "") + x[-1]
other = lambda avg: F.AVERAGES[1 - F.AVERAGES.index(avg)]
neg = lambda x: (-x[0], -x[2], -x[1])
side = lambda x: 1 if x[1] > 0 else -1 if x[2] < 0 else 0
form_word = lambda f: "joined in date order" if f == "concat" else "averaged"


def part1(N: str, C) -> str:
    return {1: f"Reading our tokens costs TerraMind-B {fmt(C)} on {N}.",
            -1: f"TerraMind-B reads our tokens better than its own pixels on {N}: {fmt(C)}, pixels minus tokens.",
            0: f"On {N}, three seeds find no cost of reading our tokens: {fmt(C)}."}[side(C)]


def part2(R) -> str:
    return {1: f"On the same tokens TerraMind-B is still ahead of our specialist by {fmt(R)}.",
            -1: f"On the same tokens our specialist is ahead of TerraMind-B by {fmt(neg(R))}.",
            0: f"On the same tokens TerraMind-B and our specialist are not told apart: {fmt(R)}."}[side(R)]


def part3(C, R, D) -> tuple:
    """(case, text, share or None)."""
    c, r, d = side(C), side(R), side(D)
    if d == 1:
        if c == 1 and r == 1:
            s = 100 * C[0] / D[0]
            return "split", f"Reading our tokens removes {C[0]:.2f} of the {D[0]:.2f} points (a share of {s:.0f}%); {R[0]:.2f} points are left on the same tokens.", s
        if c == 1 and r == -1:
            return "more than all", f"Reading our tokens removes more than the whole distance of {D[0]:.2f} points: on the same tokens our specialist is ahead by {-R[0]:.2f}.", None
        if c == 1:
            return "removes, rest not found", f"Reading our tokens removes {C[0]:.2f} of the {D[0]:.2f} points; on the same tokens no remaining difference was found, and up to {R[2]:.2f} is not ruled out.", None
        if c == -1 and r == 1:
            return "tokens better", f"TerraMind-B reads our tokens better than its pixels, so the tokens explain none of the distance of {D[0]:.2f} points; {R[0]:.2f} points are left on the same tokens.", None
        if r == 1:
            return "no cost found", f"No cost of the tokens was found, and up to {C[2]:.2f} is not ruled out; {R[0]:.2f} of the {D[0]:.2f} points are left on the same tokens.", None
        return "not split", f"Three seeds do not split the distance of {D[0]:.2f} points between reading our tokens and what is left on them.", None
    if d == -1:
        return "we lead", f"Here our specialist is ahead of TerraMind-B alone by {fmt(neg(D))}, so there is no distance to split; the first two sentences say how the lead changes on the same input.", None
    return "level", f"TerraMind-B alone and our specialist are not told apart ({fmt(D)}), so no share is given.", None


def reading(TA: dict, TK: dict, S: dict, form_tk: str = "mean", form_ta: str = "mean", avg: str = "micro", ben: dict | None = None, off=()) -> dict:
    """TA, TK: {task: {save: [a score per seed]}}; S: {task: {decode: [a score per seed]}} (BEN: headline only), BEN in the average that leads, avg.
    ben: BEN in the other average, {"TA": {save: [...]}, "TK": {save: [...]}, "S": [...] or None if our stored answers were not scored in it}: it stands
    beside and decides nothing. off: the tasks on which TA's own read makes no claim."""
    w = F.welch
    main = "lowest_loss"
    text, per = [], {}
    for t in TASKS:
        N = f"BEN in {avg} F1" if t == "ben" else F.NAME[t]
        C = w([(1, TA[t][main]), (-1, TK[t][main])])
        R = w([(1, TK[t][main]), (-1, S[t]["headline"])])
        D = w([(1, TA[t][main]), (-1, S[t]["headline"])])
        p1 = part1(N, C)
        if t == "kurosiwo" and form_tk != form_ta:
            p1 = p1[:-1] + f"; TK's dates are {form_word(form_tk)} and TA's {form_word(form_ta)}, so C holds the form too."
        case, p3, share = part3(C, R, D)
        p2 = part2(R)
        alt = {}
        for dec, label in DECODES[1:]:
            if dec not in S[t]:
                continue
            R2, D2 = w([(1, TK[t][main]), (-1, S[t][dec])]), w([(1, TA[t][main]), (-1, S[t][dec])])
            c2, t3, _ = part3(C, R2, D2)
            alt[dec] = {"R": R2, "D": D2, "part3_case": c2}
            changed = [q for q, a, b in (("part 2", side(R), side(R2)), ("part 3", case, c2)) if a != b]
            if changed:
                p3 += f" Against S {label} ({np.mean(S[t][dec]):.2f}), R reads {fmt(R2)} and D {fmt(D2)}, and {' and '.join(changed)} would change" + (f": \"{t3}\"" if "part 3" in changed else ".")
        if t == "ben" and ben:
            C2, o = w([(1, ben["TA"][main]), (-1, ben["TK"][main])]), other(avg)
            if ben["S"]:
                R2, D2 = w([(1, ben["TK"][main]), (-1, ben["S"])]), w([(1, ben["TA"][main]), (-1, ben["S"])])
                c2, t3, _ = part3(C2, R2, D2)
                changed = [q for q, a, b in (("part 1", side(C), side(C2)), ("part 2", side(R), side(R2)), ("part 3", case, c2)) if a != b]
                p3 += (f" With the same runs and scores in {o} F1, C reads {fmt(C2)}, R {fmt(R2)} and D {fmt(D2)}, and {listed(changed) if changed else 'no part'} would change"
                       + (f": \"{t3}\"" if "part 3" in changed else "."))
                alt[f"{o} F1"] = {"C": C2, "R": R2, "D": D2, "part3_case": c2}
            else:
                p3 += (f" With the same runs in {o} F1, C reads {fmt(C2)}, and part 1 would {'change' if side(C) != side(C2) else 'not change'}; our stored test answers have not been "
                       f"scored in {o} F1, so R and D do not stand in it.")
                alt[f"{o} F1"] = {"C": C2}
        if t in off:
            p3 += f" {NO_CLAIM}"
        if t == "ben" and avg == "macro":
            p3 += f" {F.NO_MACRO}."
        diff = DIFFERS["all"] + ([F.CHOSEN_IN] if t == "ben" and avg == "micro" else []) + ([DIFFERS["maps"]] if t != "ben" else []) + ([DIFFERS[t].format(tk=form_word(form_tk), same="as TA's" if form_tk == form_ta else f"TA's are {form_word(form_ta)}")] if t in ("ben", "pastis", "kurosiwo") else [])
        text.append(f"{p1} {p2} {p3} (What else differs between TK and S: {'; '.join(diff)}.)")
        last = {k: w(g) for k, g in (("C", [(1, TA[t]["final"]), (-1, TK[t]["final"])]), ("R", [(1, TK[t]["final"]), (-1, S[t]["headline"])]), ("D", [(1, TA[t]["final"]), (-1, S[t]["headline"])]))}
        per[t] = {"C": C, "R": R, "D": D, "part3_case": case, "share_percent": share, "beside": alt, "last_saves": last}
    bar = F.over_tasks([[(1, TA[t][main]), (-1, TK[t][main])] for t in TASKS])
    n = sum(side(per[t]["C"]) == 1 for t in TASKS)
    nb = sum(side(per[t]["C"]) == -1 for t in TASKS)
    head = {1: f"Over the four tasks, reading our tokens costs TerraMind-B {fmt(bar)} on average",
            0: f"Over the four tasks, three seeds find no average cost of reading our tokens: {fmt(bar)}",
            -1: f"Over the four tasks, TerraMind-B reads our tokens better than its own pixels on average: {fmt(bar)}, pixels minus tokens"}[side(bar)]
    text.append(f"{head}; C is clear above 0 on {n} of 4 tasks and clear below 0 on {nb}.")
    bar2 = F.over_tasks([[(1, (ben["TA"] if t == "ben" else TA[t])[main]), (-1, (ben["TK"] if t == "ben" else TK[t])[main])] for t in TASKS]) if ben else None
    if ben:
        text.append(f"That average has BEN in {avg} F1. With BEN in {other(avg)} F1 it reads {fmt(bar2)}, and its sentence would {'change' if side(bar2) != side(bar) else 'not change'}.")
    text.append("Intervals are 95% over the seeds (Welch), TA and TK at their lowest-loss saves; the last saves and the test samples' intervals stand beside in the record.")
    return {"per_task": per, "mean_C": bar, "tasks_C_clear_above_0": n, "tasks_C_clear_below_0": nb, "ben_score": avg, "mean_C_with_ben_in_the_other": bar2,
            "no_claim_against_ours": list(off), "c_is": C_IS, "text": text}


def stored_S(avg: str, stand_in: bool = False) -> tuple:
    """S's stored test scores with BEN in avg, and BEN's in the other average (None if our answers were not scored in it). By terramind_four's our_scores, which
    refuses if avg is micro and Thread 1's micro read is missing; a rehearsal (stand_in) makes one up."""
    c = json.loads(F.STORED.read_text())["cells"]
    ours, both = F.our_scores(avg, stand_in)
    out = {"ben": {"headline": ours["s"]["ben"]}}
    for t in TASKS[1:]:
        out[t] = {dec: c[t]["rows"][dec]["s"]["all"]["values"] for dec, _ in DECODES}
    beside = both[other(avg)]
    return out, beside and beside["s"]


def cmd_read(a) -> int:
    f = OUT_TK / f"read_{a.split}.json"
    if a.split == "test" and f.exists():
        raise SystemExit(f"{f} exists: the test is read once")
    avg = F.lead()
    d = F.rule(F.finished(), avg)
    names = chosen(d)                                                          # refuses while BEN's score is not decided
    ta = json.loads((TA_OUT / f"read_{a.split}.json").read_text())             # TA's own read, by its rule, comes first
    if ta["code_sha256"] != FROZEN or ta["ben_score"] != avg:
        raise SystemExit("TA's read is not this version's, or it has BEN in the other average")
    F.sound(names)
    res = lambda t, z, x=avg: F.score(t, {k: z[f"{t}_{k}"] for k in (("p", "y") if t == "ben" else ("cm",))}, x)
    TK, TA, bounds, ben = {}, {}, {}, {x: {"TA": {}, "TK": {}} for x in F.AVERAGES}
    for t in TASKS:
        TK[t], TA[t] = {}, {}
        for sv in ("final", "lowest_loss"):
            fs = [np.load(F.RUNS / F.run_name(t, d["pick"][t], s, d["form"] if t == "kurosiwo" else "mean") / f"{a.split}_{sv}.npz") for s in SEEDS]
            TK[t][sv] = [res(t, z) for z in fs]
            for x in F.AVERAGES if t == "ben" else ():
                ben[x]["TK"][sv] = [res(t, z, x) for z in fs]
                bounds[f"TK {t} {sv}, {x} F1"] = F.boot(fs, t, avg=x)
            if t != "ben":
                bounds[f"TK {t} {sv}"] = F.boot(fs, t)
            gs = [np.load(TA_OUT / "runs" / F.run_name(t, ta["pick"][t], s, ta["form"] if t == "kurosiwo" else "mean") / f"{a.split}_{sv}.npz") for s in SEEDS]
            TA[t][sv] = [res(t, z) for z in gs]
            back = [(TA[t][sv], ta["scores"]["TA"][t][sv])]
            for x in F.AVERAGES if t == "ben" else ():
                ben[x]["TA"][sv] = [res(t, z, x) for z in gs]
                back.append((ben[x]["TA"][sv], ta["ben_in_both"][x]["TA"][sv]))
            if max(abs(x - y) for p, q in back for x, y in zip(p, q)) > 1e-9:
                raise SystemExit(f"TA's {t} {sv} scores do not read back from its files")
    S, S2 = stored_S(avg, stand_in=a.split == "val")
    r = {"when": F.now(), "code_sha256": CODE, "split": a.split, "pick": d["pick"], "form": d["form"], "note": d["note"], "ta_pick": ta["pick"], "ta_form": ta["form"],
         "scores": {"TK": TK, "TA": TA}, "ben_in_both": ben, "S": S, "S_ben_in_the_other": S2, "sample_intervals": bounds}
    r.update(reading(TA, TK, S, d["form"], ta["form"], avg, {**ben[other(avg)], "S": S2}, ta["no_q2_claim"]))
    if a.split == "val":
        r["text"].insert(0, "REHEARSAL on validation; our side's scores are stand-ins. Nothing here may be quoted.")
    F.put(f, r)
    print("\n".join(r["text"]))
    return 0


# ------------------------------------------------------------------------------------------------- the gates
def tiny(tag: str, task: str, seed: int = 42, die: int = 0, form: str = "mean", script=__file__) -> dict:
    """A 4-update CPU run in its own process and folder, two examples an update."""
    import shutil
    import subprocess
    d = OUT_TK / "gate_runs" / tag
    if d.exists():
        shutil.rmtree(d)
    env = {**os.environ, "TMFT4TK_OUT": str(d), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "3"), "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [sys.executable, str(script), "train", "--tasks", task, "--lr", "1e-3", "--seed", str(seed), "--form", form, "--smoke", "cpu"]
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


def plan_view(e) -> int:
    return int(e[F.COLS.index("view")])


def stored_rows(t: str, view: int, split: str = "train") -> np.ndarray:
    """A view's stored tokens by a path of its own (pandas lookups and memory maps), in frame order."""
    import pandas as pd
    if t == "ben":
        return np.load(BEN_TOK, mmap_mode="r")[[view]].astype(np.int64).reshape(1, 14, 14)
    x = pd.read_parquet(tok_root(t, split) / "inputs.parquet")
    x = x[x.view == view]
    rows = x.row.tolist() if t == "cloudsen12" else x.set_index("frame").row.loc[list(FRAMES[t])].tolist()
    return np.stack([np.load(token_files(t, split)[mod_of(t, f)], mmap_mode="r")[r] for f, r in zip(FRAMES[t], rows)]).astype(np.int64).reshape(-1, 14, 14)


def t1():
    from eo.geobench.s2 import dihedral
    X, D = F.Examples(42), TokData("train")
    ok_stream, ctl_turned, ok_lookup, ctl_lookup = {}, {}, {}, {}
    for t in TASKS:
        us = (0, 1, 3551, 7103)
        got = list(D.stream([{t: [F.view(e) for e in X.at(t, u)]} for u in us]))
        same, turned = [], []
        for u, b in zip(us, got):
            for j, e in enumerate(X.at(t, u)):
                want = stored_rows(t, plan_view(e))
                x = b[t][0][j].numpy()
                same.append(np.array_equal(x, want))
                turned.append(np.array_equal(x, dihedral(want, 1)))
        ok_stream[t], ctl_turned[t] = float(np.mean(same)), float(np.mean(turned))
        ok_lookup[t] = float(np.mean([D.view(t, *F.view(e)) == plan_view(e) for e in X.p[t]]))
        nxt = []
        for e in X.p[t][::97]:
            r, k, y, x = F.view(e)
            try:
                nxt.append(D.view(t, r, (k + 1) % 8, y, x) == plan_view(e))
            except KeyError:
                nxt.append(False)
        ctl_lookup[t] = float(np.mean(nxt))
    return {"ok": min(ok_stream.values()) == 1.0 and min(ok_lookup.values()) == 1.0, "ctrl": max(ctl_lookup.values()) < 0.05 and max(ctl_turned.values()) < 0.05,
            "stream_equal_stored": ok_stream, "lookup_is_plan_view": ok_lookup, "next_turn_lookup": ctl_lookup, "stored_turned_once_more": ctl_turned}


def t2():
    import torch
    from eo.terramesh_tok import tokenizers as TZ
    torch.set_float32_matmul_precision("highest")
    X = F.Examples(42)
    P = {s: Data0(s) for s in ("train", "val")}
    K = {s: TokData(s) for s in ("train", "val")}
    enc = {}

    def toks(mod, im):
        if mod not in enc:
            enc[mod] = TZ.build(mod, "cpu")
        return TZ.encode(enc[mod], im).reshape(len(im), 14, 14).numpy()

    def compare(t, pix, tok):
        q = standard0(t, torch.from_numpy(pix[None]))
        out = {}
        for mod, im in q.items():
            if mod == "DEM":
                out[mod] = float((toks(mod, im[:1]) == tok[:1]).mean())
            elif mod == "S1GRD":
                out[mod] = float((toks(mod, im) == tok[1:]).mean())
            else:
                out[mod] = float((toks(mod, im) == tok).mean())
        return out
    same, ctl = {}, {}
    for t in TASKS:
        for e in X.p[t][[3, 9001]]:
            r, k, y0, x0 = F.view(e)
            tok = K["train"].item(t, r, k, y0, x0)[0]
            for mod, v in compare(t, P["train"].item(t, r, k, y0, x0)[0], tok).items():
                same.setdefault(f"{t} {mod}", []).append(v)
            for mod, v in compare(t, P["train"].item(t, r, (k + 1) % 8, y0, x0)[0], tok).items():
                ctl.setdefault(f"{t} {mod}", []).append(v)
        rows = K["val"].rows[t]
        y, x = (0, 0) if t != "cloudsen12" else min(q[2:] for q in K["val"].key[t])
        for i in (0, len(rows) // 2):
            tok = K["val"].item(t, rows[i], 0, y, x)[0]
            for mod, v in compare(t, P["val"].item(t, rows[i], 0, y, x)[0], tok).items():
                same.setdefault(f"{t} {mod}", []).append(v)
            for mod, v in compare(t, P["val"].item(t, rows[i + 1], 0, y, x)[0], tok).items():
                ctl.setdefault(f"{t} {mod}", []).append(v)
    m, c = ({k: round(float(np.min(v)), 4) for k, v in z.items()} for z in (same, ctl))
    return {"ok": len(m) == 5 and min(m.values()) >= 0.98, "ctrl": max(c.values()) < 0.6, "lowest_share_equal": m, "control_highest": {k: round(float(np.max(v)), 4) for k, v in ctl.items()}}


def t3():
    X, P, K = F.Examples(42), Data0("train"), TokData("train")
    eq, ctl = {}, {}
    for t in TASKS:
        es = [F.view(e) for e in X.p[t][::max(1, len(X.p[t]) // 16)][:16]]
        eq[t] = all(np.array_equal(K.label(t, *e), P.item(t, *e)[1]) for e in es)
        if t == "ben":
            other = [np.array_equal(K.label(t, *e), P.item(t, P.rows[t][(P.at[t][e[0]] + 1) % len(P.rows[t])], 0, 0, 0)[1]) for e in es]
        else:                                                                 # labels a turn leaves alone (a uniform map) cannot tell
            es = [e for e in es if not np.array_equal(P.item(t, *e)[1], P.item(t, e[0], (e[1] + 1) % 8, e[2], e[3])[1])]
            other = [np.array_equal(K.label(t, *e), P.item(t, e[0], (e[1] + 1) % 8, e[2], e[3])[1]) for e in es]
        ctl[t] = float(np.mean(other)) if len(other) >= 4 else 1.0
    return {"ok": all(eq.values()), "ctrl": max(ctl.values()) == 0.0, "labels_equal": eq, "one_turn_further_equal": ctl}


def t4():
    from eo.maps import tiling
    D = TokData("val")                                                        # raises if a val sample lacks its view
    n = {t: len(D.rows[t]) * (9 if t == "cloudsen12" else 1) for t in TASKS}
    found = {t: len(D.key[t]) if D.key[t] is not None else len(D.rows[t]) for t in TASKS}
    crops = sorted({q[2:] for q in D.key["cloudsen12"]}) == sorted((y, x) for y, x, _ in tiling.plan("cloudsen12", 512))
    refused = {}
    T = Data0("train", TASKS)
    for t in TASKS:
        try:
            D.item(t, int(T.rows[t][0]), 0, *((tiling.plan(t, 512)[0][:2]) if t == "cloudsen12" else (0, 0)))
            refused[t] = False
        except KeyError:
            refused[t] = True
    return {"ok": n == found and crops, "ctrl": all(refused.values()), "views": found, "expected": n, "crops_are_the_tiling_plan": crops, "train_row_refused": refused}


def t5():
    import torch
    from terramind_ft import CKPT
    z = torch.load(CKPT, map_location="cpu", mmap=True, weights_only=True)
    a, b = build_tk(TASKS, 42, "concat"), build0(TASKS, 42, "concat")
    names = [k for k, _ in a.encoder.named_parameters()]
    equal = lambda m: {k for k, v in m.encoder.state_dict().items() if k in z and v.shape == z[k].shape and torch.equal(v, z[k])} & set(names)
    n, fresh = equal(a), equal(build_tk(("ben",), 42, pretrained=False))
    tables = [f"encoder_embeddings.{m}.token_emb.weight" for m in TOK.values()]
    heads = {t: F.net_hash(a.heads[t]) == F.net_hash(b.heads[t]) for t in TASKS}
    c = build_tk(TASKS, 43, "concat")
    other = {t: F.net_hash(c.heads[t]) == F.net_hash(a.heads[t]) for t in TASKS}
    return {"ok": n == set(names) and set(tables) <= n and all(heads.values()) and not len(a.encoder.tokenizer), "ctrl": len(fresh) < 0.1 * len(names) and not any(other.values()),
            "parameters": len(names), "equal": len(n), "fresh_equal": len(fresh), "heads_as_TA": heads, "another_seed": other,
            "parameters_M": {k: round(sum(p.numel() for p in v.parameters()) / 1e6, 2) for k, v in (("encoder", a.encoder), *a.heads.items())}}


def t6():
    import pandas as pd
    import torch
    from eo.terramesh_tok import contract as C
    n = 3
    ids = torch.tensor([[100 * b + f for f in range(4)] for b in range(n)]).view(n, 4, 1, 1).expand(n, 4, 14, 14)
    q = standard_tk("kurosiwo", ids)
    mine = [(int(q[TOK["S1GRD"]][j, 0, 0]), int(q[TOK["DEM"]][j, 0, 0])) for j in range(3 * n)]
    pix = torch.zeros(n, 7, 224, 224)                                         # TA's own order, from its own `standard`
    for b in range(n):
        pix[b, 0] = 100 * b
        for dt in range(3):
            pix[b, 1 + 2 * dt] = 100 * b + 1 + dt
            pix[b, 2 + 2 * dt] = 100 * b + 1 + dt
    s = standard0("kurosiwo", pix)
    un = lambda m, v, c: float(v * C.V1_TOK_STD[m][c] + C.V1_TOK_MEAN[m][c])
    ta = [(round(un("S1GRD", s["S1GRD"][j, 0, 0, 0], 0)), round(un("DEM", s["DEM"][j, 0, 0, 0], 0))) for j in range(3 * n)]
    wrong = [(int(v), int(w)) for v, w in zip(ids[:, 1:, 0, 0].transpose(0, 1).flatten(), ids[:, 0, 0, 0].repeat_interleave(3))]
    pas = {}
    for split in ("train", "val"):
        x = pd.read_parquet(tok_root("pastis", split) / "inputs.parquet")
        x = x[x.frame.isin(FRAMES["pastis"])].pivot(index="view", columns="frame", values="t")[list(FRAMES["pastis"])].to_numpy()
        pas[split] = (bool((np.diff(x, axis=1) > 0).all()), bool((np.diff(x[:, ::-1], axis=1) > 0).all()))
    return {"ok": mine == ta and all(v[0] for v in pas.values()), "ctrl": wrong != ta and not any(v[1] for v in pas.values()), "tk": mine, "ta": ta, "pastis_dates_rise": pas}


def t7():
    a, b, c = tiny("alone", "kurosiwo", form="concat"), tiny("resumed", "kurosiwo", die=2, form="concat"), tiny("seed43", "kurosiwo", seed=43, form="concat")
    p = tiny("pastis", "pastis")
    L = {s: np.load(TA_OUT / "lists" / f"{t}_s{s}.npz") for s in (42, 43) for t in ("kurosiwo",)}
    P = {s: np.load(TA_OUT / "lists" / f"pastis_s{s}.npz") for s in (42, 43)}
    import hashlib as H

    def seen(z, t):
        h = H.sha256().hexdigest()
        for u in range(4):
            v = z[t][z[t][:, 0] == u][:2, 1:].astype(np.int64)
            h = H.sha256((h + H.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()).encode()).hexdigest()
        return h
    ok = a["final_sha256"] == b["final_sha256"] and b["resumed"] and not a["resumed"] and seen(L[42], "kurosiwo") == a["seen"]["kurosiwo"] and seen(P[42], "pastis") == p["seen"]["pastis"]
    ctrl = a["final_sha256"] != c["final_sha256"] and seen(L[43], "kurosiwo") != a["seen"]["kurosiwo"] and seen(P[43], "pastis") != p["seen"]["pastis"]
    return {"ok": ok, "ctrl": ctrl, "val": a["val_score"], "reread": [a[k]["reread_ok"] for k in ("final", "lowest_loss")], "code": a["code_sha256"] == CODE, "tk_record": a.get("tk")}


def t8():
    mean = lambda t, v: {(t, lr, 42, "mean"): x for lr, x in zip(GRID, v)}
    base = {**mean("ben", (72, 74, 73)), **mean("cloudsen12", (60, 62, 61)), **mean("pastis", (40, 42, 41))}
    ku = mean("kurosiwo", (65, 67, 66))
    k5 = lambda f: ("kurosiwo", 5e-5, 42, f)
    ends = {(t, 5e-5, s, "mean"): 50 for t in TASKS for s in (43, 44)}
    n = decide
    got = {"start": len(n({})["ready"]), "edge": [x for x in n({**base, **mean("kurosiwo", (65, 66, 67))})["ready"] if x[0] == "kurosiwo"],
           "form asked": [x for x in n({**base, **ku})["ready"] if x[2] == 42], "tie keeps the mean": n({**base, **ku, k5("concat"): 67.4})["form"],
           "concat wins": n({**base, **ku, k5("concat"): 67.6})["form"], "no floor": "stop" in n({**base, **mean("ben", (40, 50.5, 40))}),
           "seeds": len(n({**base, **ku, k5("concat"): 60})["ready"]), "end": n({**base, **ku, k5("concat"): 60, **ends})["end"],
           "chosen": len(chosen(n({**base, **ku, k5("concat"): 60, **ends}))), "far end wins": n({**base, **ku, ("pastis", 1e-4, 42, "mean"): 45, ("pastis", 2e-4, 42, "mean"): 46})["pick"]["pastis"],
           "a chosen run diverged": "stop" in n({**base, **ku, k5("concat"): 60, ("pastis", 5e-5, 43, "mean"): -1}), "another rate diverged": "stop" in n({**base, **ku, ("ben", 1e-4, 42, "mean"): -1})}
    want = {"start": 12, "edge": [("kurosiwo", 2e-4, 42, "mean")], "form asked": [k5("concat")], "tie keeps the mean": "mean", "concat wins": "concat", "no floor": False,
            "seeds": 8, "end": True, "chosen": 12, "far end wins": 2e-4, "a chosen run diverged": True, "another rate diverged": False}
    # with BEN in two averages, as on TA's real validation scores of 26 Dec: micro asks for 5e-5, macro for 1e-4
    two = lambda d, macro=None: {k: {"micro": v, "macro": (macro or {}).get(k, v)} for k, v in d.items()}
    b, k = lambda lr: ("ben", lr, 42, "mean"), lambda t, lr, *s: [(t, lr, x, "mean") for x in s]
    ben = two({b(2e-5): 75.64, b(5e-5): 76.53, b(1e-4): 75.75, b(2e-4): 74.67}, macro={b(2e-5): 66.57, b(5e-5): 67.93, b(1e-4): 68.84, b(2e-4): 66.84})
    grids = two({q: v for q, v in {**base, **ku, k5("concat"): 60}.items() if q[0] != "ben"})
    maps = {**grids, **two({q: v for q, v in ends.items() if q[0] != "ben"})}
    agree = {**two({q: v for q, v in base.items() if q[0] == "ben"}), **maps}
    wait, there = F.rule({**ben, **maps}, None), F.rule({**agree, **two({q: v for q, v in ends.items() if q[0] == "ben"})}, None)
    got |= {"order": [F.turn(x) for x in F.rule({}, None)["ready"]], "maps do not wait for BEN": F.rule({**ben, **grids}, None)["ready"], "waits": (wait["ready"], "ben 5e-05 in micro, 0.0001 in macro" in (wait["waits"] or ""), wait["end"]),
            "both averages agree": F.rule(agree, None)["ready"], "all there, not decided": (there["ready"], "the read needs it" in (there["waits"] or ""), there["end"]),
            "micro": F.rule({**ben, **maps}, "micro")["ready"], "macro": F.rule({**ben, **maps}, "macro")["ready"], "decided and done": F.rule({**agree, **two({q: v for q, v in ends.items() if q[0] == "ben"})}, "macro")["end"],
            "no floor in any": ["stop" in F.rule(two({**base, **mean("ben", (40, 50.5, 40)), **mean("cloudsen12", (40, 50, 40))}), x) for x in ("micro", "macro", None)],
            "one average, one rule": all(F.rule(two(q), None)["ready"] == n(q)["ready"] for q in ({}, base, {**base, **ku}, {**base, **ku, k5("concat"): 67.6}))}
    want |= {"order": [0] * 3 + [1] * 3 + [2] * 3 + [5] * 3, "maps do not wait for BEN": [(t, 5e-5, s, "mean") for s in (43, 44) for t in TASKS[1:]], "waits": ([], True, False),
             "both averages agree": k("ben", 5e-5, 43, 44), "all there, not decided": ([], True, False), "micro": k("ben", 5e-5, 43, 44), "macro": k("ben", 1e-4, 43, 44), "decided and done": True,
             "no floor in any": [False] * 3, "one average, one rule": True}
    either = {x for a in F.AVERAGES for x in decide({q: v[a] for q, v in {**ben, **maps}.items()}, avg=a)["ready"]}      # control: what either average asks for
    return {"ok": got == want, "ctrl": n({**base, **ku, k5("concat"): 67.4}, margin=0.0)["form"] == "concat" and any(x[0] == "ben" for x in either), "got": got, "differ": [k for k in want if got[k] != want[k]]}


def t9():
    def shut(p):
        try:
            open(p).close()
        except F.TestSplit:
            return True
        except FileNotFoundError:
            return False
        return False
    refused = False
    try:
        TokData("test")
    except F.TestSplit:
        refused = True
    roots = [tok_root(t, "test") / "views.parquet" for t in ("cloudsen12", "pastis", "kurosiwo")] + [tok_root("kurosiwo", "test") / "S1GRD_tok224" / "tokens.npy"]
    mean = lambda t, v, f="mean": {(t, lr, 42, f): x for lr, x in zip(GRID, v)}
    done = {k: v for t in TASKS for k, v in mean(t, (73, 75, 74)).items()} | {("kurosiwo", 5e-5, 42, "concat"): 70} | {(t, 5e-5, s, "mean"): 75 for t in TASKS for s in (43, 44)}
    done = {k: dict.fromkeys(F.AVERAGES, v) for k, v in done.items()}
    may, runs = chosen(F.rule(done, "micro")), [F.run_name(*k) for k in done]
    early = []                                                                # runs missing; or all there and BEN's score not decided
    for d, avg in (({k: v for k, v in done.items() if k[2] != 44}, "micro"), (done, None)):
        try:
            chosen(F.rule(d, avg))
            early.append(False)
        except SystemExit:
            early.append(True)
    a = argparse.Namespace(run=may[0], split="test", expect_gpu="none")
    nogo = False
    if not (OUT_TK / "GO_TEST").exists():
        try:
            cmd_predict(a)
        except SystemExit as e:
            nogo = "its own go" in str(e)
    return {"ok": refused and all(map(shut, roots)) and len(may) == len(set(may)) == 12 and set(may) <= set(runs) and len(set(runs) - set(may)) == 9 and nogo and early == [True, True],
            "ctrl": not shut(F.PACK / "ben_val_y.npy") and TokData("val", ("ben",)) is not None, "may_touch_test": may, "never": sorted(set(runs) - set(may)), "roots_shut": [shut(p) for p in roots]}


def t10():
    j = np.array([-.3, 0, .3])
    s5 = lambda m: list(m + np.array([-.4, -.2, 0, .2, .4]))

    def go(c, r, noise=1.0, plain=None, form_tk="mean", avg="micro", two=None, off=(), scored=True):
        """TA = 70, TK = 70 - c, S = 70 - c - r: so C = c, R = r and D = c + r, with three-seed noise scaled. two: C and R of BEN in its other average, there
        around 58; scored: whether our stored answers were scored in it."""
        TA = {t: {"lowest_loss": list(70 + noise * j), "final": list(69.9 + noise * j)} for t in TASKS}
        TK = {t: {"lowest_loss": list(70 - c + noise * j), "final": list(69.9 - c + noise * j)} for t in TASKS}
        S = {t: {"headline": s5(70 - c - r), **({"plain": s5(70 - c - r - plain), "k8_plain": s5(70 - c - r)} if t != "ben" and plain is not None else {})} for t in TASKS}
        v = lambda m: {"lowest_loss": list(m + noise * j), "final": list(m - .1 + noise * j)}
        ben = two and {"TA": v(58), "TK": v(58 - two[0]), "S": s5(58 - sum(two)) if scored else None}
        return reading(TA, TK, S, form_tk, "mean", avg, ben, off)
    case = lambda x, t="ben": x["per_task"][t]["part3_case"]
    x = {"split": go(3, 5), "more than all": go(5, -3), "removes, rest not found": go(3, 0.2), "tokens better": go(-2, 5), "no cost found": go(0.1, 5),
         "not split": go(2.5, 2.5, noise=4), "we lead": go(1, -4), "level": go(0.1, 0.1, noise=4), "worst": go(0.1, 14)}
    got = {k: case(v) for k, v in x.items() if k != "worst"}
    want = {k: k for k in got}
    changes = go(3, 5, plain=-6)
    p_text = next(q for q in changes["text"] if "PASTIS" in q)
    b_text = next(q for q in changes["text"] if "BEN" in q)
    kuro = next(q for q in go(3, 5, form_tk="concat")["text"] if "KuroSiwo" in q)
    extra = {"worst": case(x["worst"]) == "no cost found" and "No cost of the tokens was found" in x["worst"]["text"][0],
             "share only when both clear": x["split"]["per_task"]["ben"]["share_percent"] is not None and all(v["per_task"]["ben"]["share_percent"] is None for k, v in x.items() if k not in ("split", "worst")),
             "share value": abs((x["split"]["per_task"]["ben"]["share_percent"] or 0) - 37.5) < 1e-6,
             "decode changes named": "without the class-frequency correction" in p_text and "would change" in p_text and "would change" not in b_text,
             "form named": "C holds the form too" in kuro, "mean C": abs(x["split"]["mean_C"][0] - 3) < 1e-9 and x["split"]["tasks_C_clear_above_0"] == 4,
             "what differs": all("What else differs" in q for q in x["split"]["text"][:4]) and "acquisition date" in x["split"]["text"][0] and "map tokens" in x["split"]["text"][1],
             "costs text": x["split"]["text"][0].startswith("Reading our tokens costs TerraMind-B +3.00 points"),
             "mean costs": x["split"]["text"][4].startswith("Over the four tasks, reading our tokens costs TerraMind-B +3.00 points") and x["split"]["text"][4].endswith("clear above 0 on 4 of 4 tasks and clear below 0 on 0."),
             "mean no cost": x["level"]["text"][4].startswith("Over the four tasks, three seeds find no average cost of reading our tokens: +0.10 points") and "clear above 0 on 0 of 4 tasks and clear below 0 on 0." in x["level"]["text"][4],
             "mean better": x["tokens better"]["text"][4].startswith("Over the four tasks, TerraMind-B reads our tokens better than its own pixels on average: -2.00 points") and x["tokens better"]["text"][4].endswith("clear above 0 on 0 of 4 tasks and clear below 0 on 4."),
             "mean counts": x["tokens better"]["tasks_C_clear_below_0"] == 4 and x["split"]["tasks_C_clear_below_0"] == 0}
    b = {"agrees": go(3, 5, two=(3, 5)), "two parts": go(3, 5, two=(-2, 5)), "three parts": go(3, 5, two=(-3, -6)), "mean moves": go(3, 5, two=(-9, 5)), "macro leads": go(3, 5, avg="macro", two=(2, 4)),
         "ours not scored": go(3, 5, avg="macro", two=(3, 5), scored=False), "not scored, C turns": go(3, 5, avg="macro", two=(-3, 5), scored=False), "TA makes no claim": go(3, 5, two=(3, 5), off=("ben",))}
    q = {k: v["text"] for k, v in b.items()}
    extra |= {"other average, the same": "BEN in micro F1. " in q["agrees"][0] and "scores in macro F1, C reads +3.00 points" in q["agrees"][0] and "R +5.00 points" in q["agrees"][0] and "D +8.00 points" in q["agrees"][0] and "and no part would change." in q["agrees"][0],
              "other average, two parts": "and part 1 and part 3 would change: \"TerraMind-B reads our tokens better than its pixels" in q["two parts"][0], "other average, three parts": "and part 1, part 2 and part 3 would change: \"Here our specialist is ahead" in q["three parts"][0],
              "the mean in both": "With BEN in macro F1 it reads +3.00 points" in q["agrees"][5] and q["agrees"][5].endswith("would not change.") and abs(b["mean moves"]["mean_C_with_ben_in_the_other"][0]) < 1e-9 and q["mean moves"][5].endswith("would change."),
              "only BEN has two": all("With the same runs" not in v[i] and F.NO_MACRO not in v[i] and F.CHOSEN_IN not in v[i] for v in q.values() for i in (1, 2, 3)),
              "chosen in macro, said": F.CHOSEN_IN in q["agrees"][0] and F.CHOSEN_IN not in q["macro leads"][0], "no floor in macro, said": F.NO_MACRO in q["macro leads"][0] and F.NO_MACRO not in q["agrees"][0] and "BEN in macro F1. " in q["macro leads"][0] and "in micro F1, C reads +2.00" in q["macro leads"][0],
              "ours not scored": "have not been scored in micro F1, so R and D do not stand in it" in q["ours not scored"][0] and "part 1 would not change" in q["ours not scored"][0] and "R +" not in q["ours not scored"][0] and "part 1 would change" in q["not scored, C turns"][0],
              "no claim where TA makes none": NO_CLAIM in q["TA makes no claim"][0] and not any(NO_CLAIM in v for v in q["TA makes no claim"][1:]) and not any(NO_CLAIM in v for v in q["agrees"]),
              "one average, no second sentence": len(x["split"]["text"]) == 6 and len(q["agrees"]) == 7}
    turned = go(-3, 5)
    return {"ok": got == want and all(extra.values()), "ctrl": turned["per_task"]["ben"]["part3_case"] != "split" and not turned["text"][0].startswith("Reading our tokens costs"),
            "got": got, "extra": extra, "texts": {k: v["text"][0] for k, v in x.items()}, "pastis_with_decodes": p_text, "ben_in_both": {k: [v[0], *v[5:-1]] for k, v in q.items()}}


def t11():
    import torch
    torch.manual_seed(0)
    D = TokData("train", ("kurosiwo",))
    X = F.Examples(42)
    batch = lambda u: next(D.stream([{"kurosiwo": [F.view(e) for e in X.at("kurosiwo", u)[:2]]}]))["kurosiwo"]

    def grads(on, u):
        RECOMPUTE["on"] = on
        m = build_tk(("kurosiwo",), 42, "concat", pretrained=False)
        RECOMPUTE["on"] = False
        m.train()
        x, y = batch(u)
        F.loss_of("kurosiwo", m("kurosiwo", standard_tk("kurosiwo", x)), y).backward()
        return torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
    a, b, c = grads(False, 0), grads(True, 0), grads(False, 1)
    d, e = float((a - b).abs().max()), float((a - c).abs().max())
    return {"ok": d < 1e-6, "ctrl": e > 1e-4, "largest_difference": d, "another_batch": e}


OLD = Path("/data/enric/reports/paper_c/thread1/tm_shared/tmft4_tok/site/code/Mixture-of-Recursions-for-Vision/eo/experiments/paper_c/terramind_four_tok.py")      # the accepted version, in its frozen folder
ACCEPTED = "74559535b02aba2c4fd5168a412ada83a4108c945de30d30e5e1263f8a844a26"


def t12():
    """What `train` uses is the accepted version's, but for the lines that replace the rule; and short runs of both end on the same weights."""
    old, new, fold, fnew = OLD.read_text(), Path(__file__).read_text(), (OLD.parent / "terramind_four.py").read_text(), Path(F.__file__).read_text()
    a, b = (F.reached(s, "cmd_train") for s in (old, new))
    changed, added, gone = sorted(k for k in a.keys() & b.keys() if a[k] != b[k]), sorted(b.keys() - a.keys()), sorted(a.keys() - b.keys())
    was, now = (set(x["when loaded"].splitlines()) for x in (a, b))            # the new lines reach the new choice and TA's folder, a line both files have
    trainer = [F.reached(s, "cmd_train") for s in (fold, fnew)]
    files = None
    sums = [Path(p).resolve().parents[3] / "SHA256SUM" for p in (OLD, __file__)]
    if all(p.exists() for p in sums):                                         # in its own frozen folder: every other file is the accepted folder's
        fa, fb = (dict(reversed(l.split(None, 1)) for l in p.read_text().splitlines()) for p in sums)
        files = sorted(k for k in fa.keys() | fb.keys() if fa.get(k) != fb.get(k))
    what = ("final_sha256", "init_sha256", "seen", "train_loss", "val_loss", "val_score", "parts", "moved")
    runs = {f"{t} {f}": [{k: r[k] for k in what} for r in (tiny(f"t12_{t}_{f}_{i}", t, form=f, script=s) for i, s in enumerate((OLD, __file__)))] for t, f in
            (("ben", "mean"), ("cloudsen12", "mean"), ("pastis", "mean"), ("kurosiwo", "mean"), ("kurosiwo", "concat"))}
    same = {k: x == y for k, (x, y) in runs.items()}
    seed = {k: tiny("t12_other", "ben", seed=43)[k] for k in what}
    broken = new.replace("F.Data, F.standard, F.build = TokData, standard_tk, build_tk", "F.Data, F.standard, F.build = TokData, standard0, build_tk"), new.replace("return 8 * row + k\n", "return 8 * row\n"), new.replace('e.tokenizer = torch.nn.ModuleDict()', 'e.tokenizer = None')
    return {"ok": F.sha(OLD) == ACCEPTED and changed == ["FROZEN", "when loaded"] and added == ["TA_OUT", "decide"] and not gone and F.reached(old, "TA_OUT")["TA_OUT"] == b["TA_OUT"] and now - was == {"F.ACCEPTED = {}", 'F.LEAD = TA_OUT / "BEN_SCORE"', "F.decide = decide"} and not was - now and trainer[0] == trainer[1]
            and not {"decide", "LEAD", "ACCEPTED", "rule"} & set(trainer[1]) and all(same.values()) and files in (None, ["./eo/experiments/paper_c/terramind_four.py", "./eo/experiments/paper_c/terramind_four_tok.py"]),
            "ctrl": all(x != new and F.reached(x, "cmd_train") != b for x in broken) and seed != runs["ben mean"][1], "changed": changed, "only_in_the_new": added, "only_in_the_old": gone, "new_lines_when_loaded": sorted(now - was), "gone_lines_when_loaded": sorted(was - now),
            "compared": sorted(b), "trainer_the_same": trainer[0] == trainer[1], "same_weights": same, "files_that_differ": files}


GATES = {"T1": t1, "T2": t2, "T3": t3, "T4": t4, "T5": t5, "T6": t6, "T7": t7, "T8": t8, "T9": t9, "T10": t10, "T11": t11, "T12": t12}


def cmd_gate(a) -> int:
    f = OUT_TK / "gate.json"
    r = json.loads(f.read_text()) if f.exists() else {}
    if r.get("code_sha256") != CODE:
        r = {"code_sha256": CODE}
    for k in a.only or GATES:
        t0 = time.time()
        r[k] = GATES[k]()
        r[k]["seconds"] = round(time.time() - t0)
        F.put(f, r)
        print(k, json.dumps(r[k], default=float), flush=True)
    ok = all(r.get(k, {}).get("ok") and r[k]["ctrl"] for k in GATES)
    print("ALL PASS" if ok else "NOT ALL PASS: " + " ".join(k for k in GATES if not (r.get(k, {}).get("ok") and r[k]["ctrl"])))
    return 0 if ok or a.only else 1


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
    s.add_argument("--recompute", action="store_true", help="recompute the encoder's activations in the backward pass (T11)")
    q.add_parser("next")
    q.add_parser("chosen")
    s = q.add_parser("gate")
    s.add_argument("--only", nargs="+", choices=sorted(GATES))
    s = q.add_parser("read")
    s.add_argument("--split", choices=("val", "test"), default="test")
    s = q.add_parser("predict")
    s.add_argument("--run", required=True)
    s.add_argument("--split", choices=("val", "test"), required=True)
    s.add_argument("--expect-gpu", required=True)
    a = p.parse_args()
    if a.cmd == "train":
        a.weights, a.miswire, a.miswire_from = None, None, None               # the frozen trainer's gate-only options, unused here
    return {"train": cmd_train, "next": F.cmd_next, "chosen": cmd_chosen, "gate": cmd_gate, "read": cmd_read, "predict": cmd_predict}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
