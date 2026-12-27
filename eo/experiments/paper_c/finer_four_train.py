#!/usr/bin/env python
"""Paper C, C16.TOF: C16.TO with one change: the picture's four finer blocks stand where the first copy of its normal block stood. `mor` env.

The rule is in docs/plans/paper_c_c16_scaling.md, "C16.TOF". Everything but the tokens of a sequence is C16.TO's (terramind_four_ours.py, frozen, imported and not edited): network, first weights,
decoders, examples and their order, updates, loss, schedule, both saves, scores. Two arms:
    TOF   finer, finer, finer, finer, normal     990 tokens; the features are the last block's
    TOR   normal, five times                     990 tokens; the control for the longer input. Refused until finer_four_read.py allows it and GO_TOR names this code
The four finer blocks are Section 26's of the TerraMind plan: block 2a + b holds, at place (r, c), the finer token at row 2r + a, column 2c + b of the 28 x 28 grid (finer_four_encode.py), so a
place's four finer tokens stand 198, 396, 594 and 792 before its normal one.
Names replaced in the frozen modules: F.build (the encoder's token layout), F.Data, F.standard, F.CODE and F.RUNS.
    train --task T --arm A --seed S       one run at TO's rate, resumable (terramind_four.cmd_train)
    use   --task T --arm TOF --seed S     both saves read again with another picture's finer blocks, and with another picture's normal block
    ref                                   `.venv`: transformers' own hidden states of 990 stored tokens, for F3
    gate  [--only F1 ...]                 F1-F7 and F9, CPU (F8 is the read's)

GATES, each with a control that must fail
F1  with the normal block twice the features are TO's bit for bit, and the first weights are those of TO's stored runs (control: another seed)
F2  every finer token lands in its own place and quarter, for all 8 turns, and the four quarters are the whole picture (controls: two blocks exchanged; one turn further)
F3  the hidden states of the 990 tokens equal transformers' own (controls: another picture's; positions that start again at every block)
F4  another last token in any finer block changes every feature that is read (control: the last normal token leaves the places before it alone)
F5  at 16-bit floats the features are finite and close to those at 32 (control: the plain way overflows)
F6  a 4-update CPU run, stopped and resumed, ends where an uninterrupted one does and sees TO's examples (controls: another seed; the other arm)
F7  the normal block and the labels are TO's for each view, and every finer view is the right one's (controls: another view's; a view that was not encoded is refused)
F9  test cannot be opened, no other rate, seed or task starts, and TOR refuses (control: validation opens, TOF's setting is accepted)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("TOF_OUT", "/data/enric/reports/paper_c/thread1/tm_shared/tmft4_fine"))
os.environ["TMFT4TO_OUT"] = str(OUT)                                          # before the import: the frozen scripts write into this arm's folder
sys.path.insert(0, str(HERE))

import numpy as np                                                            # noqa: E402
import terramind_four_ours as O                                               # noqa: E402

K, F, S = O.K, O.F, O.S
O_FROZEN = "a02f89e4"
if not O.ME.startswith(O_FROZEN):
    raise SystemExit(f"terramind_four_ours.py is {O.ME[:12]}, not the frozen {O_FROZEN}")
ME = F.sha(__file__)
CODE = f"{O.ME[:12]}+{ME}"
FINE = Path(os.environ.get("TOF_FINE", "/data/enric/data/tmft4/fine"))
TASKS, SEEDS, ARMS = ("cloudsen12", "pastis"), F.SEEDS, ("TOF", "TOR")
RATE = {"cloudsen12": 2.5e-5, "pastis": 1e-4}                                 # TO's chosen ones, no search
BLOCKS = 5
ARM = {"now": "TOF"}


# ------------------------------------------------------------------------------------------------- the tokens
def deal(fine: np.ndarray) -> np.ndarray:
    """(..., 784), a 28 x 28 grid in raster order -> (..., 4, 14, 14): block 2a + b holds the tokens at row 2r + a, column 2c + b."""
    z = np.asarray(fine)
    n = z.ndim - 1
    z = z.reshape(*z.shape[:-1], 14, 2, 14, 2)
    return z.transpose(*range(n), n + 1, n + 3, n, n + 2).reshape(*z.shape[:-4], 4, 14, 14)


class FineData(K.TokData):
    """TO's data; a view's tokens are (dates, 5, 14, 14): the four finer blocks, then the normal one. swap: "finer" or "normal" takes that part from another picture, half the split further on."""

    def __init__(self, split: str, tasks=TASKS, swap: str | None = None):
        super().__init__(split, tasks)
        self.swap, self.fine, self.pos, self.meta = swap, {}, {}, {}
        for t in tasks:
            if ARM["now"] == "TOR":
                continue
            d = FINE / f"{t}_{split}"
            self.meta[t] = m = json.loads((d / "metadata.json").read_text())
            if F.sha(d / "tokens.npy") != m["tokens_sha256"] or F.sha(d / "views.npy") != m["views_sha256"] or not m["normal_tokens_again"]["ok"]:
                raise SystemExit(f"{d}: not the files its record names")
            v = np.load(d / "views.npy")
            self.fine[t], self.pos[t] = F.Array(d / "tokens.npy"), {int(q[0]): i for i, q in enumerate(v)}
            bad = [q.tolist() for q in v[:: max(1, len(v) // 1000)] if self.view(t, *q[1:]) != q[0]]
            if bad or len(self.pos[t]) != len(v) or self.fine[t].n != len(v):
                raise SystemExit(f"{d}: views that are not the stored ones: {bad[:3]}")
        self.other = {t: dict(zip(map(int, self.rows[t]), map(int, np.roll(self.rows[t], max(1, len(self.rows[t]) // 2))))) for t in tasks}

    def finer(self, t: str, view: int) -> np.ndarray:
        return deal(self.fine[t].read(self.pos[t][int(view)]).astype(np.int64))      # (dates, 4, 14, 14); a view that was not encoded is a KeyError

    def five(self, t: str, view: int, normal_of: int | None = None) -> np.ndarray:
        x = self.tokens(t, view if normal_of is None else normal_of)[:, None]
        return np.repeat(x, BLOCKS, 1) if ARM["now"] == "TOR" else np.concatenate([self.finer(t, view), x], 1)

    def item(self, t: str, row: int, k: int = 0, y0: int = 0, x0: int = 0):
        own, y = self.view(t, row, k, y0, x0), self.label(t, row, k, y0, x0)
        if self.swap is None:
            return self.five(t, own), y
        far = self.view(t, self.other[t][int(row)], k, y0, x0)
        return (self.five(t, far, own) if self.swap == "finer" else self.five(t, own, far)), y


def standard_fine(t: str, x):
    """(n, dates, blocks, 14, 14) -> {input: (n * dates, blocks, 14, 14)}, sample-major, then date."""
    return {K.TOK["S2L2A"]: x.long().flatten(0, 1)}


# ------------------------------------------------------------------------------------------------- the network
def encoder(pretrained: bool, blocks: int = BLOCKS):
    """TO's encoder for S2 with another sequence: as many blocks as given, the last one read."""
    import torch
    e = O.encoder(("S2L2A",), pretrained)
    e.order = ("S2L2A",) * blocks                                             # its forward reads the block of this length's end

    def tokens(self, x: dict):
        q = x[K.TOK["S2L2A"]]
        if q.ndim != 4 or q.shape[1] != len(self.order):
            raise ValueError(f"{tuple(q.shape)}: not {len(self.order)} blocks")
        return torch.cat([self.block("S2L2A", q[:, j]) for j in range(q.shape[1])], 1)
    e.tokens = types.MethodType(tokens, e)
    return e


def build_fine(tasks, seed: int, form: str = "mean", pretrained: bool = True):
    if len(tasks) != 1 or tasks[0] not in TASKS or form != "mean":
        raise SystemExit("clouds or crops, one at a time")
    return O.with_encoder(lambda: encoder(pretrained), tasks, seed, form)


F.build, F.Data, F.standard, F.CODE = build_fine, FineData, standard_fine, CODE


def runs(arm: str) -> Path:
    return OUT / arm / "runs"


# --------------------------------------------------------------------------------------------------- the commands
def allowed(a) -> None:
    """Which run may start: TO's rates and seeds only; TOR after the read's yes and its own go."""
    if a.task not in TASKS or a.seed not in SEEDS or a.arm not in ARMS:
        raise SystemExit("not a run of this rule")
    if a.arm == "TOR" and a.smoke != "cpu":
        r, g = OUT / "read_val.json", OUT / "GO_TOR"
        if not r.exists() or not json.loads(r.read_text()).get("tor_may_run", {}).get(a.task):
            raise SystemExit("TOR refused: the read does not allow it for this task")
        if not g.exists() or CODE not in g.read_text():
            raise SystemExit("TOR refused: it needs its own go, with this code")


def cmd_train(a) -> int:
    allowed(a)
    O.RECOMPUTE["on"], ARM["now"], F.RUNS = a.recompute, a.arm, runs(a.arm)
    t = a.task
    q = argparse.Namespace(tasks=t, lr=1e-3 if a.smoke == "cpu" else RATE[t], seed=a.seed, form="mean", smoke=a.smoke, expect_gpu=a.expect_gpu, die_after=a.die_after, weights=None, miswire=None, miswire_from=None)
    meta = {}
    if a.arm == "TOF":
        for s in ("train", "val"):
            meta[s] = json.loads((FINE / f"{t}_{s}" / "metadata.json").read_text())
            if meta[s]["tiny"] and a.smoke != "cpu":
                raise SystemExit("the finer tokens here are the CPU checks' few views")
        if a.smoke != "cpu":
            have, want = np.load(FINE / f"{t}_train" / "views.npy")[:, 0], np.unique(F.Examples(a.seed).p[t][:, F.COLS.index("view")])
            if not np.isin(want, have).all():
                raise SystemExit("a view of the plan has no finer tokens")
    r = F.cmd_train(q)
    f = F.RUNS / F.run_name(t, q.lr, a.seed, "mean", a.smoke) / "done.json"
    d = json.loads(f.read_text()) if f.exists() else {"tof": None}
    if "tof" not in d:
        d["tof"] = {"code": CODE, "arm": a.arm, "blocks": BLOCKS, "tokens": BLOCKS * O.BLOCK, "recompute": a.recompute, "base_sha256": S.N6_SHA, "finer": {s: m["tokens_sha256"] for s, m in meta.items()},
                    "normal_tokens_again": {s: m["normal_tokens_again"] for s, m in meta.items()}}
        F.put(f, d)
    return r


def cmd_use(a) -> int:
    import torch
    if a.arm != "TOF":
        raise SystemExit("only TOF has two parts to exchange")
    t, dev = a.task, "cpu" if a.expect_gpu == "none" else "cuda"
    gpu = "cpu" if dev == "cpu" else F.card(a.expect_gpu)
    rd = runs("TOF") / F.run_name(t, 1e-3 if a.smoke == "cpu" else RATE[t], a.seed, "mean", a.smoke)
    d = json.loads((rd / "done.json").read_text())
    if (rd / "use.json").exists():
        print("read already")
        return 0
    if d["code_sha256"] != CODE or d["diverged"]:
        raise SystemExit("another version's run, or one that diverged")
    amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda")
    m = build_fine((t,), a.seed, pretrained=False).to(dev)
    out = {"run": rd.name, "when": F.now(), "gpu": gpu, "code_sha256": CODE}
    for name in ("lowest_loss", "final"):
        f = rd / d[name]["file"]
        if F.sha(f) != d[name]["sha256"]:
            raise SystemExit(f"{f} is not the run's file")
        m.load_state_dict(torch.load(f, map_location=dev))
        out[name], keep = {}, {}
        for swap in (None, "finer", "normal"):
            r = F.evaluate(m, FineData("val", (t,), swap), (t,), dev, amp, 2 if a.smoke == "cpu" else None)[t]
            out[name][swap or "own"], keep[swap or "own"] = r["score"], r["cm"]
        if abs(out[name]["own"] - d[name]["val_score"][t]) > 0.1:
            raise SystemExit(f"{name}: {out[name]['own']:.2f} is not the run's {d[name]['val_score'][t]:.2f}")
        np.savez_compressed(rd / f"use_{name}.npz", **keep)
    F.put(rd / "use.json", out)
    print(json.dumps(out), flush=True)
    return 0


def some(t: str, split: str = "val", n: int = 3) -> np.ndarray:
    """(n * dates, 5, 14, 14) tokens of the first encoded views."""
    D = FineData(split, (t,))
    return np.concatenate([D.five(t, v) for v in list(D.pos[t])[:n]])[:n]


def cmd_ref(a) -> int:
    import torch
    from transformers import LlamaForCausalLM
    m = LlamaForCausalLM.from_pretrained(S.N6, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    q, out = O.our_rows("S2L2A"), {}
    for t in TASKS:
        x = some(t)
        ids = torch.from_numpy(np.stack([np.concatenate([np.concatenate([[q[-2]], np.asarray(q[:15360])[b.reshape(196)], [q[-1]]]) for b in p]) for p in x]))
        pos = torch.arange(ids.shape[1]).expand(len(ids), -1)
        with torch.no_grad():
            run = lambda p: torch.stack([m.model(input_ids=ids, position_ids=p, output_hidden_states=True, use_cache=False).hidden_states[i] for i in S.TAKE]).numpy()
            out |= {f"{t}_x": x, f"{t}_ids": ids.numpy(), f"{t}_states": run(pos), f"{t}_restarted": run(pos % O.BLOCK)}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "ref.npz", **out)
    print("ref", {k: v.shape for k, v in out.items()})
    return 0


# ------------------------------------------------------------------------------------------------------ the gates
def f1() -> dict:
    import torch
    z = some("cloudsen12", n=2)[:, 4]                                         # (2, 14, 14) normal tokens
    x = torch.from_numpy(z)
    to, two = O.encoder(("S2L2A",), True).eval(), encoder(True, 2).eval()
    with torch.no_grad():
        a, b = to({K.TOK["S2L2A"]: x}), two({K.TOK["S2L2A"]: torch.stack([x, x], 1)})
        c = two({K.TOK["S2L2A"]: torch.stack([x.flip(0), x], 1)})
    ref = Path(os.environ.get("TOF_TO", "/data/enric/reports/paper_c/thread1/tm_shared/tmft4_ours")) / "runs"
    first = {t: {s: (F.net_hash(build_fine((t,), s)), json.loads((ref / F.run_name(t, RATE[t], s, "mean") / "done.json").read_text())["init_sha256"]) for s in SEEDS[:2]} for t in TASKS}
    return {"ok": len(a) == len(b) == 12 and all(torch.equal(p, q) for p, q in zip(a, b)) and all(h == w for v in first.values() for h, w in v.values()),
            "ctrl": not any(torch.equal(p, q) for p, q in zip(a, c)) and all(v[42][0] != v[43][1] for v in first.values()), "first_weights": {t: {s: h[:12] for s, (h, _) in v.items()} for t, v in first.items()}}


def f2() -> dict:
    import finer_four_encode as E
    import torch
    from eo.geobench.s2 import dihedral
    pic = np.arange(784).reshape(28, 28)                                      # a picture whose pixels name their own finer cell
    normal = lambda p: p.reshape(14, 2, 14, 2).transpose(0, 2, 1, 3).reshape(14, 14, 4)      # the four cells of each normal token's place

    def path(p):                                                              # quarters cut by the encoder's code, 1 pixel a token, joined and dealt
        q = E.quarters(torch.from_numpy(np.ascontiguousarray(p))[None, None]).numpy()
        return deal(E.join(q.reshape(4, 196)))[0]
    right, wrong = [], []
    for k in range(8):
        p = np.asarray(dihedral(pic, k))
        got = path(p).transpose(1, 2, 0)
        right.append(np.array_equal(got, normal(p)))
        wrong.append(np.array_equal(got[..., [0, 2, 1, 3]], normal(p)) or np.array_equal(got, normal(np.asarray(dihedral(pic, (k + 1) % 8)))))
    whole = E.quarters(torch.from_numpy(pic)[None, None]).numpy()
    joined = np.block([[whole[0, 0], whole[1, 0]], [whole[2, 0], whole[3, 0]]])
    return {"ok": all(right) and np.array_equal(joined, pic) and sorted(path(pic).ravel()) == list(range(784)), "ctrl": not any(wrong), "turns": len(right)}


def f3() -> dict:
    import torch
    z, r = np.load(OUT / "ref.npz"), {}
    far = lambda p, q: float(max(np.linalg.norm(a[-197:-1] - b[-197:-1]) / np.linalg.norm(b[-197:-1]) for a, b in zip(p.reshape(-1, *p.shape[2:]), q.reshape(-1, *q.shape[2:]))))
    enc, rows = encoder(True).eval(), torch.tensor(O.our_rows("S2L2A"))
    for t in TASKS:
        x = {K.TOK["S2L2A"]: torch.from_numpy(z[f"{t}_x"])}
        with torch.no_grad():
            ids = enc.tokens(x)
            h = enc.states(ids)
            got, feat = np.stack([h[i].numpy() for i in S.TAKE]), enc(x)
        r[t] = {"ids_equal": bool(np.array_equal(rows[ids].numpy(), z[f"{t}_ids"])), "tokens": ids.shape[1], "error": far(got, z[f"{t}_states"]),
                "features_are_the_last_block": all(np.array_equal(feat[j].numpy(), got[i][:, -197:-1]) for i, j in enumerate((2, 5, 8, 11))),
                "ctrl_another_picture": far(np.roll(got, 1, 1), z[f"{t}_states"]), "ctrl_positions_restarted": far(got, z[f"{t}_restarted"])}
    return {"ok": all(v["ids_equal"] and v["tokens"] == 990 and v["features_are_the_last_block"] and v["error"] < 1e-4 for v in r.values()),
            "ctrl": all(min(v["ctrl_another_picture"], v["ctrl_positions_restarted"]) > 100 * max(v["error"], 1e-6) for v in r.values()), **r}


def f4() -> dict:
    import torch
    enc = encoder(True).eval().double()
    x = torch.from_numpy(some("cloudsen12", n=1))

    def feats(q):
        with torch.no_grad():
            f = enc({K.TOK["S2L2A"]: q})
        return torch.stack([f[i][0] for i in (2, 5, 8, 11)])
    base, r = feats(x), {}
    size = base.norm(dim=-1).mean(1, keepdim=True)
    for j in range(BLOCKS):
        q = x.clone()
        q[0, j, 13, 13] = (q[0, j, 13, 13] + 1) % 15360
        d = (feats(q) - base).norm(dim=-1) / size
        r[f"block {j + 1}"] = {"smallest": float(d.min()), "before the change": float(d[:, :195].max())}
    return {"ok": all(r[f"block {j}"]["smallest"] > 1e-12 for j in (1, 2, 3, 4)), "ctrl": r["block 5"]["before the change"] == 0.0 and r["block 5"]["smallest"] == 0.0, **r}


def f5() -> dict:
    import torch
    enc, r = encoder(True).eval(), {}
    for t in TASKS:
        x = {K.TOK["S2L2A"]: torch.from_numpy(some(t, n=1))}
        with torch.no_grad():
            full = enc(x)
            with torch.autocast("cpu", dtype=torch.float16):
                half = enc(x)
        r[t] = {"finite": all(bool(torch.isfinite(h).all()) for h in half), "error": max(float((h.float() - f).norm() / f.norm()) for h, f in zip(half, full))}
    g = S.g4()
    return {"ok": all(v["finite"] and v["error"] < 0.05 for v in r.values()) and g["ok"], "ctrl": g["ctrl"], **r}


def tiny(tag: str, t: str, seed: int = 42, die: int = 0, arm: str = "TOF", more=()) -> dict:
    """A 4-update CPU run in its own process and folder, two examples an update; its weights stay for `use` where the tag asks."""
    import shutil
    d = OUT / "gate_runs" / tag
    if d.exists():
        shutil.rmtree(d)                                                      # this gate's own folder
    env = {**os.environ, "TOF_OUT": str(d), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "3"), "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("TMFT4TO_OUT", None), env.pop("TMFT4TK_OUT", None), env.pop("TMFT4_OUT", None)
    go = lambda *x: subprocess.run([sys.executable, __file__, *x, "--task", t, "--arm", arm, "--seed", str(seed), "--smoke", "cpu", *more], env=env, capture_output=True, text=True)
    if die:
        z = go("train", "--die-after", str(die))
        assert z.returncode == 9, z.stderr[-1500:]
    z = go("train")
    assert z.returncode == 0, z.stderr[-1500:]
    r = json.loads(next(d.glob("*/runs/*/done.json")).read_text())
    r["resumed"] = "resumed after" in z.stdout
    if tag == "alone":
        u = go("use")
        assert u.returncode == 0, u.stderr[-1500:]
        r["use"] = json.loads(next(d.glob("*/runs/*/use.json")).read_text())
    for f in d.glob("*/runs/*/*.pt"):
        f.unlink()
    return r


def f6() -> dict:
    t = "cloudsen12"
    a, b, c, e = tiny("alone", t), tiny("resumed", t, die=2, more=("--recompute",)), tiny("seed43", t, seed=43), tiny("tor", t, arm="TOR")
    p = tiny("crops", "pastis", more=("--recompute",))
    L = {(q, s): np.load(K.TA_OUT / "lists" / f"{q}_s{s}.npz") for q in TASKS for s in (42, 43)}
    return {"ok": a["final_sha256"] == b["final_sha256"] and b["resumed"] and not a["resumed"] and all(O.seen(L[q, 42], q) == r["seen"][q] for q, r in ((t, a), ("pastis", p)))
            and all(q[s]["reread_ok"] for q in (a, p) for s in ("final", "lowest_loss")) and all(q["code_sha256"] == CODE and all(q["moved"].values()) for q in (a, p)) and a["init_sha256"] == e["init_sha256"] and a["seen"] == e["seen"],
            "ctrl": a["final_sha256"] != c["final_sha256"] and a["final_sha256"] != e["final_sha256"] and all(O.seen(L[q, 43], q) != r["seen"][q] for q, r in ((t, a), ("pastis", p))),
            "use": {k: a["use"][k] for k in ("lowest_loss", "final")}, "record": a["tof"]}


def f7() -> dict:
    r = {}
    for t in TASKS:
        for split in ("train", "val"):
            D, B = FineData(split, (t,)), K.TokData(split, (t,))
            v = np.load(FINE / f"{t}_{split}" / "views.npy")[:12]
            it = [(D.item(t, *q[1:]), B.item(t, *q[1:])) for q in v]
            near = lambda i, j: float((it[i][0][0][:, 4] == it[j][1][0]).mean())
            # a finer token's own picture: the finer blocks of a view share the normal block's place only through the pixels, so the link is the record's views, checked against the store
            gone = False
            try:
                D.finer(t, max(D.pos[t]) + 10 ** 6)
            except KeyError:
                gone = True
            far = FineData(split, (t,), "finer") if split == "val" else None
            ex = far and [far.item(t, *q[1:])[0] for q in v[:2]]
            r[f"{t} {split}"] = {"ok": all(np.array_equal(a[0][:, 4], b[0]) and np.array_equal(a[1], b[1]) for a, b in it) and all(np.array_equal(D.view(t, *q[1:]), q[0]) for q in v) and gone
                                 and (ex is None or all(np.array_equal(e[:, 4], i[0][0][:, 4]) and np.array_equal(e[:, :4], D.finer(t, D.view(t, D.other[t][int(q[1])], *q[2:]))) for e, i, q in zip(ex, it, v))),
                                 "ctrl": all(near(i, (i + 1) % len(it)) < 0.5 for i in range(len(it))) and (ex is None or all(not np.array_equal(e[:, :4], i[0][0][:, :4]) for e, i in zip(ex, it))), "again": D.meta[t]["normal_tokens_again"]}
    return {"ok": all(v["ok"] and v["again"]["ok"] for v in r.values()), "ctrl": all(v["ctrl"] for v in r.values()), **r}


def f9() -> dict:
    def refused(f, *e):
        try:
            f()
        except e:
            return True
        return False
    ask = lambda **k: argparse.Namespace(**{**dict(task="cloudsen12", arm="TOF", seed=42, smoke=None), **k})
    r = {"test data": refused(lambda: FineData("test", ("cloudsen12",)), F.TestSplit), "test tokens": refused(lambda: open(K.tok_root("cloudsen12", "test") / "views.parquet"), F.TestSplit),
         "another seed": refused(lambda: allowed(ask(seed=45)), SystemExit), "another task": refused(lambda: allowed(ask(task="ben")), SystemExit),
         "TOR": all(refused(lambda t=t: allowed(ask(arm="TOR", task=t)), SystemExit) for t in TASKS),
         "a rate": "--lr" not in subprocess.run([sys.executable, __file__, "train", "--help"], capture_output=True, text=True).stdout}
    return {"ok": all(r.values()), "ctrl": not refused(lambda: allowed(ask()), SystemExit) and not refused(lambda: FineData("val", ("cloudsen12",)), Exception), **r}


GATES = {"F1": f1, "F2": f2, "F3": f3, "F4": f4, "F5": f5, "F6": f6, "F7": f7, "F9": f9}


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
    bad = [k for k in GATES if not (r.get(k, {}).get("ok") and r[k]["ctrl"])]
    print("ALL PASS" if not bad else "NOT ALL PASS: " + " ".join(bad))
    return 0 if not bad or a.only else 1


def main() -> int:
    p = argparse.ArgumentParser()
    q = p.add_subparsers(dest="cmd", required=True)
    for c in ("train", "use"):
        s = q.add_parser(c)
        s.add_argument("--task", choices=TASKS, required=True)
        s.add_argument("--arm", choices=ARMS, default="TOF")
        s.add_argument("--seed", type=int, required=True)
        s.add_argument("--smoke", choices=("cpu", "gpu", "cost"))
        s.add_argument("--expect-gpu", default="none")
        s.add_argument("--recompute", action="store_true")
        s.add_argument("--die-after", type=int, default=0)
    q.add_parser("ref")
    s = q.add_parser("gate")
    s.add_argument("--only", nargs="+", choices=sorted(GATES))
    a = p.parse_args()
    return {"train": cmd_train, "use": cmd_use, "ref": cmd_ref, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
