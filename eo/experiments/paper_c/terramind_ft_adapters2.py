#!/usr/bin/env python
"""Paper C: every weight or adapters on MM-5B, the second try. In the first one (terramind_ft_adapters.py) all eight runs came apart.

    O     our pretrained decoder in the one-recipe loop, every weight trained: its chosen rate, seeds 42 and 43 again, now in bf16
    O_a   the same network, loop and decoders, but rank-16 adapters on a frozen decoder, in bf16, their own rate searched
    S     our own way: the same kind of adapters, map tokens, 8 votes (stored; it trained in bf16 too)
terramind_ft_adapters.py and what it stands on do the work, unchanged. New here: the number format, the adapters' rate, which runs count, the order of the
runs, and the decoders' running averages renewed. The rule was written before this code (plan, Section 20.7).

    train     --arm O|O_a --adapters A --decoders D --seed S --expect-gpu CARD   (--smoke gpu|cpu)     O: --adapters 0, its one rate in --decoders
    arm       CPU  the next run, the choice, or STOP with its reason
    cost      --arm O|O_a --expect-gpu CARD       20 steps on training crops; nothing saved or scored
    averages  --run R --save score|loss --expect-gpu CARD   a chosen run on the selection crops, before and after its averages are renewed
    matters   CPU  whether any chosen network moves by a point, so that the test maps are drawn both ways
    predict   --run R --save score|loss --expect-gpu CARD   (--renewed: with those averages)      both: --try walks a short run through on 64 selection crops
    gate      CPU  B1-B7, each with a control that must fail
B1 the loop, the map step and the card check ask for bf16; a step whose gradient is not finite is left out (controls: without the switch; without the test)
B2 at the start the features are O's bit for bit, and so are the decoders' first weights (controls: one planted adapter; the other seed)
B3 one step equals two optimizers run apart at each of the adapters' rates (control: one rate for both)
B4 the order of the runs and the choice on made-up outcomes: all come apart, some do, one seed does, the next best is close, the hours end (control: the
   first try's rule names a rate where every run came apart)
B5 what counts as healthy: every stored run of O does, none of the first try's does (control: without the floor two of those reach epoch 11 or more)
B6 a run stopped after an epoch and resumed ends at the same weights, and only adapters and decoders move (controls: another rate; O moves the rest)
B7 test maps only for the chosen runs, never after a stop; renewed ones only where renewing matters (control: the answers change once the last run is there)
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

_B = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
os.environ.setdefault("TMFT_SAME_OUT", str(_B / "adapters2"))
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np                                                                    # noqa: E402
import terramind_ft_adapters as A                                                     # noqa: E402
import terramind_ft_averages as V                                                     # noqa: E402

L, S = A.L, A.S
CODE = hashlib.sha256(Path(__file__).read_bytes() + (A.CODE + V.CODE).encode()).hexdigest()
O_RATE, SAVES = 1e-4, ("score", "loss")                                               # O's rate: chosen on the TITAN V, repeated on A100s
ADAPTERS, DECODERS, BELOW, ABOVE = (3e-3, 1e-3, 3e-4), (1e-4, 5e-4), 1e-4, 2.5e-3     # BELOW and ABOVE: one step beyond an end that wins
FLOOR, FROM, MOVES, OVER, SHORT = 30.0, 3, 1.0, "HOURS_OVER", "NO_STEP_BEYOND"        # from epoch FROM on, two epochs in a row under FLOOR end a run
CLOSE = S.MARGIN                                                                      # 2.63: the noise between two rates (16.1)
mean = lambda m: float(np.mean(list(m.values())))


def name(arm: str, a: float, d: float, s: int) -> str:
    return f"ours_pretrained_bf16_lr{d:g}_s{s}" if arm == "O" else f"ours_adapters_bf16_a{a:g}_d{d:g}_s{s}"


def key(run: str) -> tuple:
    """name() read backwards: (arm, adapters' rate, decoders' rate, seed)."""
    n = run.removesuffix("_smoke")
    if m := re.fullmatch(r"ours_pretrained_bf16_lr([^_]+)_s(\d+)", n):
        return "O", 0.0, float(m[1]), int(m[2])
    m = re.fullmatch(r"ours_adapters_bf16_a([^_]+)_d([^_]+)_s(\d+)", n)
    return "O_a", float(m[1]), float(m[2]), int(m[3])


# ------------------------------------------------------------------------------------------------ the number format
class Plain:
    """bf16 needs no loss scale. A step whose gradient is not finite is left out, as the loop's own scaler does."""

    def __init__(self, *_, **__):
        pass

    def scale(self, loss):
        return loss

    def unscale_(self, opt):
        pass

    def step(self, opt):
        import torch
        if all(bool(torch.isfinite(p.grad).all()) for g in opt.param_groups for p in g["params"] if p.grad is not None):
            opt.step()

    def update(self):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, _):
        pass


def bf16() -> None:
    """Whatever asks for 16-bit floats with a range of 65,504 gets bf16, and no loss scale."""
    import torch
    if torch.autocast.__qualname__ == "bf16.<locals>.Autocast":
        return
    plain = torch.autocast

    class Autocast(plain):
        def __init__(self, device_type, dtype=None, **k):
            super().__init__(device_type, torch.bfloat16 if dtype is torch.float16 else dtype, **k)
    torch.autocast, torch.amp.GradScaler = Autocast, Plain


def network(arm: str, rate: float):
    """The loop with O's encoder, or with the adapters on it at their own rate. Returns terramind_ft."""
    if arm == "O":
        return A.swap_all("ours", "pretrained")
    A.LR = rate
    return A.swap()


# ------------------------------------------------------------------------------------------------- which runs count
class CameApart(Exception):
    """epoch, mean mIoU, and every epoch's scores and losses."""


def low(miou: dict) -> tuple | None:
    """From epoch FROM on, the first epoch that reads under FLOOR right after another one that did. A single one can be the running averages alone."""
    m = {int(e): mean(q) for e, q in miou.items()}
    return next(((e, m[e]) for e in sorted(m) if e > FROM and max(m[e], m[e - 1]) < FLOOR), None)


def fault(d: dict) -> str | None:
    """Why a run does not count, in words; None for a healthy one. The loop counts its epochs from 0, `low` from 1."""
    if q := d["diverged"]:
        return {"score": f"read under {FLOOR:.0f} after epochs {q['epoch'] - 1} and {q['epoch']}", "selection": f"had no finite selection loss after epoch {q['epoch'] + 1}"}.get(
            q["step"], f"had 30 steps in a row without a finite gradient in epoch {q['epoch'] + 1}")
    if len(d["miou"]) != 25 or not all(math.isfinite(x) for x in d["hist"].values()):
        return "did not finish 25 epochs with a finite selection loss"
    if x := low(d["miou"]):
        return f"read under {FLOOR:.0f} after epochs {x[0] - 1} and {x[0]}"
    return "did not give its own score again from its saves" if not (d["reread_ok"] and d["top_ok"]) else None if d["wrong_image_ok"] else "read another crop's tokens nearly as well"


healthy = lambda d: fault(d) is None


def watch(TF, rd: Path) -> None:
    """The loop asks top_epoch after every epoch: the place to end a run that has come apart, and to note how large the features are. They are written
    each time, so a run that is resumed keeps the epochs before."""
    top, big, build, f = TF.top_epoch, [0.0] * 4, TF.build, rd / "values.json"

    def look(miou, hist):
        TF.put(f, (json.loads(f.read_text()) if f.exists() else {}) | {str(max(map(int, miou))): [round(v, 1) for v in big]})
        big[:] = [0.0] * 4
        if x := low(miou):
            raise CameApart(*x, miou, hist)
        return top(miou, hist)

    def built(*x, **k):
        m = build(*x, **k)

        def note(mod, _, out):
            if not mod.training:
                for j, i in enumerate((2, 5, 8, 11)):
                    big[j] = max(big[j], float(out[i].detach().float().abs().max()))
        m.encoder.register_forward_hook(note)
        return m
    TF.top_epoch, TF.build = look, built


# --------------------------------------------------------------------------------------------- the order of the runs
def search(done: dict, over: bool = False, beyond: bool = True) -> dict:
    """done: {(adapters' rate, decoders' rate, seed): (mean, L3) on the selection crops, or None for a run that is not healthy}. The next run, the choice, or
    a stop. Only healthy runs are ranked, and a pair of rates is chosen only with two healthy seeds. The best pair at seed 42 gets seed 43; so does the next
    best if it lies within CLOSE of it, and then the mean of the two seeds decides. over: the hours have ended. beyond=False: they do not hold both a further
    step beyond an end that wins and the second seed, so the second seed goes first; a step already made still counts."""
    ok = {k: v for k, v in done.items() if v}
    at = lambda c, s=42: ok[(*c, s)][0]
    rank = lambda cells: sorted((c for c in dict.fromkeys(cells) if (*c, 42) in ok), key=lambda c: -at(c))
    best = lambda cells: next(iter(rank(cells)), None)
    wide = lambda c: abs(ok[(*c, 42)][1] - ok[(*c, 43)][1]) > S.THIRD                  # its two seeds at L3

    def near(line: list) -> tuple:
        """The best pair with two healthy seeds, the pair after it, and whether that one is close enough for a second seed."""
        lead = next(c for c in line if (*c, 43) in ok)
        after = next(iter(line[line.index(lead) + 1:]), None)
        return lead, after, after is not None and at(lead) - at(after) <= CLOSE

    def choice(line: list, **k) -> dict:
        lead, after, close = near(line)
        c = max([lead] + [after] * (close and (*after, 43) in ok), key=lambda q: at(q) + at(q, 43))
        d = sorted({q[1] for q in done if q[0] == c[0]})                              # the decoders' rates tried at these adapters
        end = "only" if len(d) == 1 else "lowest" if c[1] == d[0] else "highest" if c[1] == d[-1] else None
        second = None if after is None else "not needed" if not close else "healthy" if (*after, 43) in ok else "not healthy" if (*after, 43) in done else "not run"
        return {"choice": [*c], "seeds": [42, 43] + [44] * ((*c, 44) in ok), "tried": sorted({q[:2] for q in done}, key=lambda q: -(ok.get((*q, 42)) or (0,))[0]),
                "came_apart": sorted([*q] for q, v in done.items() if not v), "at_an_end": [c[0] == min(q[0] for q in done), end],     # the adapters' lowest rate tried; the decoders' lowest, highest or only one
                "dropped": [[*q] for q in line[:line.index(lead)]], "lead": [*lead], "next": None if after is None else {"pair": [*after], "behind": at(lead) - at(after), "second_seed": second}, **k}

    def walk():
        """Every step asks for a run until it is there."""
        d0, cells = DECODERS[0], [(a, DECODERS[0]) for a in ADAPTERS]
        for c in cells:
            yield (*c, 42), "the adapters' rate"
        if best(cells) is None:
            cells.append((BELOW, d0))
            yield (*cells[-1], 42), "no rate of the adapters has held: one step below"
            if best(cells) is None:
                return "no run at seed 42 was healthy"
        a = best(cells)[0]
        cells.append((a, DECODERS[1]))
        yield (*cells[-1], 42), "the decoders' rate"
        a, d = best([(a, x) for x in DECODERS])
        if a == ADAPTERS[-1] and (beyond or (BELOW, d, 42) in done):
            cells.append((BELOW, d))
            yield (*cells[-1], 42), "the adapters' lowest rate is the best: one step below"
            a = best([(a, d), (BELOW, d)])[0]
        if d == DECODERS[1] and (beyond or (a, ABOVE, 42) in done):
            cells.append((a, ABOVE))
            yield (*cells[-1], 42), "the decoders' highest rate is the best: one step above"
        line = rank(cells)
        for c in line:
            yield (*c, 43), "second seed"
            if (*c, 43) in ok:
                break
        else:
            return "no pair of rates has two healthy seeds"
        _, after, close = near(line)
        if close:
            yield (*after, 43), "the next best pair is close: its second seed"
        r = choice(line)
        if wide(r["choice"]):
            yield (*r["choice"], 44), "the two seeds are more than 3 points apart at L3"
        return r
    w, r = walk(), None
    while r is None:
        try:
            k, why = next(w)
            if k not in done:
                r = {"run": k, "why": why}
        except StopIteration as x:
            r = x.value if isinstance(x.value, dict) else {"stop": x.value}
    if "run" not in r or not over:
        return r
    line = rank(k[:2] for k in ok if k[2] == 42)
    if not any((*c, 43) in ok for c in line):
        return {"stop": "the hours ended before any pair of rates had two healthy seeds"}
    c = choice(line)
    third = (*c["choice"], 44)
    return c | {"missing": [[*r["run"]]] + ([[*third]] if wide(c["choice"]) and third not in done and third != r["run"] else [])}


def finished() -> dict:
    """{(arm, adapters' rate, decoders' rate, seed): (mean, L3) at the best-scoring save, None for a run that is not healthy}."""
    out = {}
    for f in sorted((S.OUT / "runs").glob("ours_*_bf16_*/done.json")):
        if f.parent.name.endswith("_smoke"):
            continue
        d = json.loads(f.read_text())
        out[key(f.parent.name)] = (mean(q), q["L3"]) if healthy(d) and (q := d["miou"][str(d["top"])]) else None
    return out


def faults() -> dict:
    """{(adapters' rate, decoders' rate, seed): why the run does not count, or None} of every run with adapters."""
    return {key(f.parent.name)[1:]: fault(json.loads(f.read_text())) for f in sorted((S.OUT / "runs").glob("ours_adapters_bf16_*/done.json")) if not f.parent.name.endswith("_smoke")}


def state() -> dict:
    """O_a's search first. O's two seeds run only once O_a has a choice, since without one there is nothing to compare."""
    done = finished()
    r = search({k[1:]: v for k, v in done.items() if k[0] == "O_a"}, over=(S.OUT / OVER).exists(), beyond=not (S.OUT / SHORT).exists())
    if "run" in r:
        return r | {"run": ("O_a", *r["run"])}
    if "stop" in r:
        return r
    for s in (42, 43):
        k = ("O", 0.0, O_RATE, s)
        if k not in done:
            return {"run": k, "why": "every weight again, in bf16"}
        if done[k] is None:
            return {"stop": f"every weight in bf16, seed {s}, is not healthy"}
    return r


def chosen() -> list:
    r = state()
    if "choice" not in r:
        raise SystemExit(f"no finished comparison: {r}")
    return [name("O_a", *r["choice"], s) for s in r["seeds"]] + [name("O", 0.0, O_RATE, s) for s in (42, 43)]


def gated() -> None:
    g = json.loads((S.OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the checks have not passed on this version")


def cmd_arm(a) -> int:
    r = state()
    print("--arm {} --adapters {:g} --decoders {:g} --seed {}".format(*r["run"]) if "run" in r else f"STOP {r['stop']}" if "stop" in r else "CHOICE " + json.dumps(r))
    return 0


def cmd_train(a) -> int:
    L.here()
    k = (a.arm, a.adapters, a.decoders, a.seed)
    if key(name(*k)) != k:
        raise SystemExit("rates of another form")
    if not a.smoke:
        gated()
        r = state()
        if k != r.get("run") and not (S.OUT / "runs" / name(*k)).exists():
            raise SystemExit(f"not the rule's next run: {r}")
    bf16()
    TF, t0 = network(a.arm, a.adapters), time.time()
    TF.run_name = lambda x: name(*k) + ("_smoke" if x.smoke else "")
    more = {"adapters": [A.RANK, A.ALPHA, a.adapters, 0.0]} if a.arm == "O_a" else {}
    c = argparse.Namespace(cmd="train", way="all", decoder="upernet", lr=a.decoders, schedule="fixed", seed=a.seed, input="tokens", levels=[1, 2, 3], smoke=a.smoke, repeat=False, die_after=a.die_after,
                           expect_gpu=a.expect_gpu, net="ours", start="pretrained" if a.arm == "O" else "adapters", added_by=CODE, numbers="bf16", **more)
    rd = TF.RUNS / TF.run_name(c)
    watch(TF, rd)
    try:
        r = TF.cmd_train(c)
    except CameApart as x:
        e, m, miou, hist = x.args
        r = 0
        TF.put(rd / "done.json", {"run": rd.name, "cfg": {q: v for q, v in vars(c).items() if q not in ("cmd", "expect_gpu", "die_after")}, "when": TF.now(), "code_sha256": TF.CODE, "seconds": round(time.time() - t0),
                                  "diverged": {"epoch": e, "step": "score", "mean_miou": round(m, 2)}, "miou": miou, "hist": hist})
        (rd / "last.pt").unlink(missing_ok=True)                                      # this run's own optimizer state, 1.7 GB
        print(json.dumps({"run": rd.name, "ended": f"two epochs in a row under {FLOOR:.0f}: {m:.1f} after epoch {e}"}), flush=True)
    return r


def cmd_cost(a) -> int:
    L.here()
    bf16()
    S.OUT = S.OUT / f"cost_{a.arm}"                                                   # one card check per arm
    S.OUT.mkdir(parents=True, exist_ok=True)
    S.swap = lambda *_: network(a.arm, ADAPTERS[0])
    return S.cmd_cost(argparse.Namespace(net="ours", start="pretrained" if a.arm == "O" else "adapters", expect_gpu=a.expect_gpu))


# --------------------------------------------------------------------------------------- the averages, and the test maps
def renewed(m, TF, d: dict, save: str, batches: int = 0) -> int:
    """The decoders' running averages taken again on the training crops of the epoch that ended with this save (or its first batches). No weight changes."""
    import torch
    e, tr, was = (d["top"] if save == "score" else d["best"]["epoch"]) - 1, TF.PX.e6_dataset("train", d["cfg"]["seed"]), V.weights_hash(m)
    views = np.asarray([tr.view_at(i, e) for i in range(TF.E * TF.BATCH)], np.int64)
    if hashlib.sha256(views.tobytes()).hexdigest() != d["views"][str(e)]:
        raise SystemExit("not the training crops of the epoch that ended with this save")

    def run(q, x):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            return TF.heads(q, TF.forward(q, x.cuda(), "tokens"))
    n = V.renew(m, (x for x, _ in TF.Data("tokens").batches(views[:batches * TF.BATCH] if batches else views)), run)
    if V.weights_hash(m) != was or n != (batches or TF.E):
        raise SystemExit("renewing the averages changed a weight, or missed crops")
    return n


def cmd_averages(a) -> int:
    import torch
    L.here()
    bf16()
    if a.run.endswith("_smoke") != a.try_:
        raise SystemExit("a short run is only tried, and only a short run is")
    if not a.try_:
        gated()
        if a.run not in chosen():
            raise SystemExit("only for the chosen runs")
    out = S.OUT / "averages" / f"{a.run}@{a.save}.json"
    if out.exists():
        print("done already")
        return 0
    d, (arm, rate, _, seed) = json.loads((S.OUT / "runs" / a.run / "done.json").read_text()), key(a.run)
    TF = network(arm, rate)
    gpu, (file, sha) = TF.PX.card(a.expect_gpu), (("top_file", "top_sha256") if a.save == "score" else ("best_file", "best_sha256"))
    if TF.sha(S.OUT / "runs" / a.run / d[file]) != d[sha]:
        raise SystemExit("the saved weights are not the run's")
    m = TF.build("tokens", "upernet", [1, 2, 3], seed, pretrained=False)
    torch.set_float32_matmul_precision("highest")                                     # importing terratorch lowers it
    m.load_state_dict(torch.load(S.OUT / "runs" / a.run / d[file], map_location="cpu", weights_only=True))
    m.cuda().eval()
    D = TF.Data("tokens")
    par, val = {k: torch.from_numpy(v.astype(np.int64)).cuda() for k, v in TF.parents().items()}, np.sort(D.v.view[D.v.split == "val"].to_numpy())
    val = val[:64] if a.try_ else val

    def scored() -> dict:
        cm = {k: np.zeros((TF.NCLS[int(k[1])],) * 2, np.int64) for k in m.levels}
        for x, y in D.batches(val):
            y = y.cuda().long()
            seen = y > 0
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                o = TF.heads(m, TF.forward(m, x.cuda(), "tokens"))
            for k, q in o.items():
                q, lv = q.float(), int(k[1])
                q[:, 0] = -torch.inf
                c = TF.NCLS[lv]
                cm[k] += torch.bincount((par[lv][y][seen] - 1) * c + q.argmax(1)[seen] - 1, minlength=c * c).reshape(c, c).cpu().numpy()
        return {k: TF.score(c) for k, c in cm.items()}
    before = scored()
    stored = d["miou"][str(d["top"] if a.save == "score" else d["best"]["epoch"])]
    if not a.try_ and max(abs(before[k] - stored[k]) for k in before) > 0.1:
        raise SystemExit(f"the stored network does not give its own score again: {before} against {stored}")
    n = renewed(m, TF, d, a.save, batches=4 if a.try_ else 0)
    after = scored()
    out.parent.mkdir(parents=True, exist_ok=True)
    TF.put(out, {"run": a.run, "save": a.save, "gpu": gpu, "when": TF.now(), "code_sha256": CODE, "batches": n, "before": before, "after": after, "moves": mean(after) - mean(before)})
    print(out.name, f"{mean(before):.2f} -> {mean(after):.2f}", flush=True)
    return 0


def matters() -> bool:
    """One of the chosen networks moves by a point or more: then the test maps of all of them are drawn both ways."""
    files = [S.OUT / "averages" / f"{n}@{s}.json" for n in chosen() for s in SAVES]
    if not all(f.exists() for f in files):
        raise SystemExit("the averages of the chosen runs have not all been renewed yet")
    d = [json.loads(f.read_text()) for f in files]
    if any(x["code_sha256"] != CODE for x in d):
        raise SystemExit("averages renewed by another version")
    return any(abs(x["moves"]) >= MOVES for x in d)


def cmd_matters(a) -> int:
    print("BOTH WAYS" if matters() else "AS STORED")
    return 0


def cmd_predict(a) -> int:
    L.here()
    bf16()
    if a.run.endswith("_smoke") != a.try_:
        raise SystemExit("a short run is only tried, and only a short run is")
    if not a.try_:
        gated()
        if a.run not in chosen():
            raise SystemExit("test maps are written for the chosen runs of the finished comparison only")
        if matters() < a.renewed:
            raise SystemExit("renewing the averages moves no chosen network by a point: no second set of maps")
    arm, rate, *_ = key(a.run)
    TF = network(arm, rate)
    import torch
    import terramind_ft_read as RD
    build, d = RD.TF.build, json.loads((S.OUT / "runs" / a.run / "done.json").read_text())

    def full(*x, **k):
        m = build(*x, **k)
        torch.set_float32_matmul_precision("highest")                                 # importing terratorch lowers it
        load = m.load_state_dict

        def then(sd, *y, **z):
            r = load(sd, *y, **z)
            renewed(m.cuda().eval(), TF, d, a.save, batches=4 if a.try_ else 0)
            return r
        if a.renewed:
            m.load_state_dict = then
        return m
    RD.TF.build = full
    RD.SAVES |= {f"{s}_renewed": RD.SAVES[s] for s in SAVES}
    return RD.cmd_predict(argparse.Namespace(run=a.run, split="val" if a.try_ else "test", save=a.save + "_renewed" * a.renewed, draws=False, limit=64 if a.try_ else 0, expect_gpu=a.expect_gpu))


# --------------------------------------------------------------------------------------------------------- the gate
def b1() -> dict:
    import torch
    text = {f: (HERE / f).read_text() for f in ("terramind_ft.py", "terramind_ft_read.py", "terramind_ft_same.py")}
    x = torch.randn(4, 4)

    def kind():
        with torch.autocast("cpu", dtype=torch.float16):
            return (x @ x).dtype
    before = kind()
    bf16()
    after = kind()

    def step(times: float, tested: bool):
        p = torch.nn.Parameter(torch.ones(3))
        o, s = torch.optim.SGD([p], lr=1.0), torch.amp.GradScaler("cuda", enabled=True)
        s.scale(p.sum() * times).backward()
        s.unscale_(o)
        torch.nn.utils.clip_grad_norm_([p], 1.0)
        s.step(o) if tested else o.step()
        s.update()
        return p.detach()
    fine, left, untested = step(1.0, True), step(math.inf, True), step(math.inf, False)
    asks = {f: [t.count("torch.autocast("), t.count("GradScaler(")] for f, t in text.items()}
    return {"ok": after is torch.bfloat16 and bool((left == 1).all()) and abs(float((1 - fine).norm()) - 1) < 1e-5 and asks["terramind_ft.py"] == [1, 1] and asks["terramind_ft_read.py"] == [1, 0],
            "ctrl": before is torch.float16 and not bool(torch.isfinite(untested).all()), "asks": asks}


def b2() -> dict:
    A.LR = ADAPTERS[1]
    return A.a2()


def b3() -> dict:
    import torch
    plain = next(c for c in torch.optim.AdamW.__mro__ if c.__qualname__ == "AdamW")     # torch's own, also after a swap
    make = lambda: [torch.nn.Parameter(torch.randn(6, 5, generator=torch.Generator().manual_seed(i))) for i in range(3)]
    lr, far, out = 5e-4, lambda a, b: max(float((p - q).abs().max()) for p, q in zip(a, b)), {}
    for rate in (*ADAPTERS, BELOW):
        A.LR = rate
        ours, apart, one = make(), make(), make()
        for p, k in zip(ours, (True, False, True)):
            p.adapter = k
        mine, single = A.two_rates(plain)(ours, lr=lr, weight_decay=0.05), plain(one, lr=lr, weight_decay=0.05)
        two = plain([apart[0], apart[2]], lr=rate, weight_decay=0.0), plain([apart[1]], lr=lr, weight_decay=0.05)
        for t, f in enumerate((0.5, 1.0, 0.25)):
            for ps in (ours, apart, one):
                for i, p in enumerate(ps):
                    p.grad = torch.randn(6, 5, generator=torch.Generator().manual_seed(100 * t + i))
            for o, base in ((mine, lr), (two[0], rate), (two[1], lr), (single, lr)):
                for g in o.param_groups:
                    g["lr"] = base * f
                o.step()
        out[f"{rate:g}"] = [far(ours, apart), far(ours, one)]
    return {"ok": all(x < 1e-7 for x, _ in out.values()), "ctrl": all(y > 1e-4 for _, y in out.values()), "largest difference from two optimizers, and from one": out}


def b4() -> dict:
    def play(f, hours: int = 99, steps: int = 99):
        done, order = {}, []
        for _ in range(20):
            r = search(done, over=len(order) >= hours, beyond=len(order) < steps)
            if "run" not in r:
                return r, order
            order.append(r["run"])
            done[r["run"]] = f(*r["run"])
        raise RuntimeError("no end")
    hill = lambda a0, d0, s43=0.0, s44=0.0: lambda a, d, s: (50 - 4 * abs(math.log(a / a0) / math.log(3)) - 5 * abs(math.log(d / d0) / math.log(5)) + {43: s43, 44: s44}.get(s, 0),) * 2
    but = lambda f, bad: lambda *k: None if bad(*k) else f(*k)
    first = [(a, 1e-4, 42) for a in ADAPTERS]
    mid = hill(1e-3, 1e-4)
    close = lambda lead, after: lambda a, d, s: None if (v := {(1e-3, 1e-4): {42: 50, 43: lead}, (3e-4, 1e-4): {42: 49, 43: after}}.get((a, d), {}).get(s, 44)) is None else (v, v)      # 1 point apart at seed 42
    five = [*first, (1e-3, 5e-4, 42), (1e-3, 1e-4, 43)]
    got = {"all come apart": play(lambda *_: None), "the middle rate": play(mid), "the lowest rate": play(hill(1e-4, 1e-4)), "decoders want more": play(hill(1e-3, 2.5e-3)), "our recipe's rate": play(hill(3e-3, 1e-4)),
           "only the lowest holds": play(but(hill(3e-3, 1e-4), lambda a, d, s: a > 3e-4)), "one seed of the best comes apart": play(but(mid, lambda a, d, s: (a, d, s) == (1e-3, 1e-4, 43))),
           "every second seed comes apart": play(but(mid, lambda a, d, s: s == 43)), "a third seed": play(hill(1e-3, 1e-4, s43=3.5)), "the third seed comes apart": play(but(hill(1e-3, 1e-4, s43=3.5), lambda a, d, s: s == 44)),
           "both ends win": play(hill(1e-4, 2.5e-3)), "no hours beyond the adapters' end": play(hill(1e-4, 1e-4), steps=0), "no hours beyond the decoders' end": play(hill(1e-3, 2.5e-3), steps=0),
           "both ends win, hours for one": play(hill(1e-4, 2.5e-3), steps=5),
           "all come apart, no hours beyond": play(lambda *_: None, steps=0), "hours end before a pair": play(mid, 4), "hours end before the third seed": play(hill(1e-3, 1e-4, s43=3.5), 5),
           "the next best is close and wins": play(close(47, 50)), "the next best is close and loses": play(close(50.5, 47)), "the next best is close and comes apart": play(close(50, None)),
           "the next best wins and needs a third seed": play(close(46, 53)), "no hours for the next best": play(close(50, 50), 5), "no hours for the next best nor a third seed": play(close(46, 50), 5)}
    want = {"all come apart": ("stop", [*first, (1e-4, 1e-4, 42)]), "the middle rate": ([1e-3, 1e-4], [*first, (1e-3, 5e-4, 42), (1e-3, 1e-4, 43)]),
            "the lowest rate": ([1e-4, 1e-4], [*first, (3e-4, 5e-4, 42), (1e-4, 1e-4, 42), (1e-4, 1e-4, 43)]),
            "decoders want more": ([1e-3, 2.5e-3], [*first, (1e-3, 5e-4, 42), (1e-3, 2.5e-3, 42), (1e-3, 2.5e-3, 43)]), "our recipe's rate": ([3e-3, 1e-4], [*first, (3e-3, 5e-4, 42), (3e-3, 1e-4, 43)]),
            "only the lowest holds": ([3e-4, 1e-4], [*first, (3e-4, 5e-4, 42), (1e-4, 1e-4, 42), (3e-4, 1e-4, 43)]),
            "one seed of the best comes apart": ([3e-3, 1e-4], [*five, (3e-3, 1e-4, 43), (3e-4, 1e-4, 43)]),
            "every second seed comes apart": ("stop", [*first, (1e-3, 5e-4, 42), (1e-3, 1e-4, 43), (3e-3, 1e-4, 43), (3e-4, 1e-4, 43), (1e-3, 5e-4, 43)]),
            "a third seed": ([1e-3, 1e-4], [*first, (1e-3, 5e-4, 42), (1e-3, 1e-4, 43), (1e-3, 1e-4, 44)]), "the third seed comes apart": ([1e-3, 1e-4], [*first, (1e-3, 5e-4, 42), (1e-3, 1e-4, 43), (1e-3, 1e-4, 44)]),
            "both ends win": ([1e-4, 2.5e-3], [*first, (3e-4, 5e-4, 42), (1e-4, 5e-4, 42), (1e-4, 2.5e-3, 42), (1e-4, 2.5e-3, 43)]),
            "both ends win, hours for one": ([1e-4, 5e-4], [*first, (3e-4, 5e-4, 42), (1e-4, 5e-4, 42), (1e-4, 5e-4, 43)]),
            "no hours beyond the adapters' end": ([3e-4, 1e-4], [*first, (3e-4, 5e-4, 42), (3e-4, 1e-4, 43)]), "no hours beyond the decoders' end": ([1e-3, 5e-4], [*first, (1e-3, 5e-4, 42), (1e-3, 5e-4, 43)]),
            "all come apart, no hours beyond": ("stop", [*first, (1e-4, 1e-4, 42)]), "hours end before a pair": ("stop", [*first, (1e-3, 5e-4, 42)]), "hours end before the third seed": ([1e-3, 1e-4], five),
            "the next best is close and wins": ([3e-4, 1e-4], [*five, (3e-4, 1e-4, 43)]), "the next best is close and loses": ([1e-3, 1e-4], [*five, (3e-4, 1e-4, 43)]),
            "the next best is close and comes apart": ([1e-3, 1e-4], [*five, (3e-4, 1e-4, 43)]), "the next best wins and needs a third seed": ([3e-4, 1e-4], [*five, (3e-4, 1e-4, 43), (3e-4, 1e-4, 44)]),
            "no hours for the next best": ([1e-3, 1e-4], five), "no hours for the next best nor a third seed": ([1e-3, 1e-4], five)}
    said = lambda r: "stop" if "stop" in r else r["choice"]
    ok = {k: (said(got[k][0]), got[k][1]) == want[k] for k in want}
    ok["seeds"] = [got[k][0]["seeds"] for k in ("a third seed", "the third seed comes apart", "the middle rate", "the next best wins and needs a third seed")] == [[42, 43, 44], [42, 43], [42, 43], [42, 43, 44]]
    ok["named"] = got["one seed of the best comes apart"][0]["came_apart"] == [[1e-3, 1e-4, 43]] and got["the middle rate"][0]["came_apart"] == []
    ok["missing"] = {k: v[0].get("missing") for k, v in got.items() if "missing" in v[0]} == {"hours end before the third seed": [[1e-3, 1e-4, 44]], "no hours for the next best": [[3e-4, 1e-4, 43]],
                                                                                             "no hours for the next best nor a third seed": [[3e-4, 1e-4, 43], [1e-3, 1e-4, 44]]}
    ok["dropped"] = {k: v[0]["dropped"] for k, v in got.items() if v[0].get("dropped")} == {"one seed of the best comes apart": [[1e-3, 1e-4]]}
    after = {k: (v[0]["next"]["pair"], round(v[0]["next"]["behind"], 1), v[0]["next"]["second_seed"]) for k, v in got.items() if "choice" in v[0] and (v[0]["next"]["second_seed"] != "not needed" or k == "the middle rate")}
    ok["the next best"] = after == {"the middle rate": ([3e-3, 1e-4], 4.0, "not needed"), "one seed of the best comes apart": ([3e-4, 1e-4], 0.4, "healthy"), **{k: ([3e-4, 1e-4], 1.0, x) for k, x in (
        ("the next best is close and wins", "healthy"), ("the next best is close and loses", "healthy"), ("the next best is close and comes apart", "not healthy"), ("the next best wins and needs a third seed", "healthy"),
        ("no hours for the next best", "not run"), ("no hours for the next best nor a third seed", "not run"))}}
    ok["the ends"] = {k: got[k][0]["at_an_end"] for k in ("the middle rate", "the lowest rate", "decoders want more", "no hours beyond the decoders' end", "no hours beyond the adapters' end", "one seed of the best comes apart")} == {
        "the middle rate": [False, "lowest"], "the lowest rate": [True, "only"], "decoders want more": [False, "highest"], "no hours beyond the decoders' end": [False, "highest"], "no hours beyond the adapters' end": [True, "lowest"],
        "one seed of the best comes apart": [False, "only"]}
    ok["never a run that came apart"] = all("choice" not in r or not any(tuple(r["choice"]) == tuple(k[:2]) and k[2] in r["seeds"] for k in r["came_apart"]) for r, _ in got.values())
    old = A.rule({(r, s): (0.0, 0.0) for r in (2e-5, 1e-4, 5e-4, 2.5e-3) for s in (42, 43)})
    return {"ok": all(ok.values()), "ctrl": "choice" in old and "stop" in got["all come apart"][0], "failed": [k for k, v in ok.items() if not v], "the first try's rule, every run at 0": old.get("choice")}


def b5() -> dict:
    read = lambda p: {f.parent.name: json.loads(f.read_text()) for f in sorted(S.BASE.glob(p)) if not f.parent.name.endswith("_smoke")}
    o = read("same/a100/runs/ours_pretrained_*/done.json") | {f"{k} (TITAN V)": v for k, v in read("same/runs/ours_pretrained_lr0.0001_*/done.json").items()}
    first = read("adapters/runs/ours_adapters_*/done.json")
    ends = {k: (low(d["miou"]) or (None,))[0] for k, d in first.items()}
    curve = lambda **k: {str(e): {"L1": v, "L2": v, "L3": v} for e in range(1, 26) for v in [k.get(f"e{e}", 45.0)]}
    one = next(iter(o.values()))
    limit = [(x := low(curve(**k))) and (x[0], round(x[1], 1)) for k in ({}, {"e1": 5, "e2": 5, "e3": 29}, {"e3": 29, "e5": 29, "e7": 29}, {"e3": 29, "e4": 29.9}, {"e24": 10, "e25": 12}, {"e3": 30, "e4": 30})] == [None, None, None, (4, 29.9), (25, 12.0), None]
    why = {"healthy": fault(one), "two epochs under 30": fault(one | {"miou": curve(e6=12, e7=20)}), "stopped there": fault({"diverged": {"epoch": 7, "step": "score"}}), "gradients": fault({"diverged": {"epoch": 6, "step": 225}}),
           "loss": fault({"diverged": {"epoch": 12, "step": "selection"}}), "short": fault(one | {"miou": dict(list(curve().items())[:20])}), "saves": fault(one | {"top_ok": False}), "another crop": fault(one | {"wrong_image_ok": False})}
    words = why == {"healthy": None, "two epochs under 30": "read under 30 after epochs 6 and 7", "stopped there": "read under 30 after epochs 6 and 7", "gradients": "had 30 steps in a row without a finite gradient in epoch 7",
                    "loss": "had no finite selection loss after epoch 13", "short": "did not finish 25 epochs with a finite selection loss", "saves": "did not give its own score again from its saves", "another crop": "read another crop's tokens nearly as well"}
    return {"ok": len(o) == 4 and all(healthy(d) for d in o.values()) and len(first) == 8 and not any(healthy(d) for d in first.values()) and limit and words,
            "ctrl": sum(len(d["miou"]) >= 11 for d in first.values()) == 2 and sorted(e for e in ends.values() if e) == [4, 4, 4], "the limit on made-up curves": limit, "the reasons": words,
            "O's lowest epoch": round(min(mean(m) for d in o.values() for m in d["miou"].values()), 1), "the first try's runs would have ended after epoch": ends}


def tiny(tag: str, arm: str, a: float, seed: int, resume: bool = False) -> dict:
    """Two epochs of two steps on the CPU, in this gate's own scratch folder. With the weights that moved."""
    import shutil
    import subprocess
    import torch
    d = S.OUT / "gate_smoke" / tag
    if d.exists():
        shutil.rmtree(d)
    env = {**os.environ, "TMFT_SAME_OUT": str(d), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2"), "CUDA_VISIBLE_DEVICES": ""}
    env.pop("TMFT_OUT", None)
    go = lambda *x: subprocess.run([sys.executable, __file__, "train", "--arm", arm, "--adapters", f"{a:g}", "--decoders", "1e-4", "--seed", str(seed), "--smoke", "cpu", "--expect-gpu", "none", *x], env=env, capture_output=True, text=True)
    if resume:
        z = go("--die-after", "1")
        assert z.returncode == 9, z.stderr[-3000:]
    z = go()
    if z.returncode or (resume and "resumed after epoch 1" not in z.stdout):
        raise SystemExit(f"{tag}: rc {z.returncode}\n{z.stdout[-1000:]}\n{z.stderr[-3000:]}")
    p = next((d / "runs").glob("*/done.json"))
    r = json.loads(p.read_text()) | {"values": json.loads((p.parent / "values.json").read_text()), "folder": p.parent.name}
    m0 = network(arm, a).build("tokens", "upernet", (1, 2, 3), 42).state_dict() if tag in ("whole", "every") else {}
    if m0:
        m1 = torch.load(p.parent / "last.pt", map_location="cpu", weights_only=False)["model"]
        kind = lambda n: "decoders" if n.startswith("levels.") else "adapters" if "lora_" in n else "the rest"
        r["moved"] = {k: [sum(not torch.equal(m0[n], m1[n]) for n in m0 if kind(n) == k), sum(kind(n) == k for n in m0)] for k in ("adapters", "decoders", "the rest")}
        r["same_names"] = set(m0) == set(m1)
    shutil.rmtree(d)
    return r


def b6() -> dict:
    L.here()
    x = {"whole": tiny("whole", "O_a", 1e-3, 42), "resumed": tiny("resumed", "O_a", 1e-3, 42, resume=True), "another rate": tiny("another rate", "O_a", 3e-4, 42), "every": tiny("every", "O", 0.0, 42)}
    h, a, o = {k: v["last_weights_sha256"] for k, v in x.items()}, x["whole"]["moved"], x["every"]["moved"]
    ok = {"healthy, in bf16": all(v["encoder_moved"] and not v["diverged"] and v["cfg"]["numbers"] == "bf16" and math.isfinite(v["best"]["ce"]) for v in x.values()),
          "both epochs' largest values": all(sorted(v["values"]) == ["1", "2"] and all(len(q) == 4 and min(q) > 0 for q in v["values"].values()) for v in x.values()),
          "resumed as whole": h["whole"] == h["resumed"], "the same tensors": x["whole"]["same_names"], "all adapters move": a["adapters"] == [14 * S.DEPTH] * 2, "nothing else in the encoder": a["the rest"][0] == 0,
          "the decoders move": a["decoders"][0] > 0.9 * a["decoders"][1], "their settings": x["whole"]["cfg"]["adapters"] == [16, 32, 1e-3, 0.0],
          "their folders": [v["folder"] for v in x.values()] == [name("O_a", 1e-3, 1e-4, 42) + "_smoke"] * 2 + [name("O_a", 3e-4, 1e-4, 42) + "_smoke", name("O", 0, 1e-4, 42) + "_smoke"]}
    return {"ok": all(ok.values()), "failed": [k for k, v in ok.items() if not v], "ctrl": h["another rate"] != h["whole"] and o["the rest"][0] > 200, "moved, of": a, "O moves, of": o, "values": x["whole"]["values"], "main_memory_GB": max(v["main_memory_GB"] for v in x.values())}


def b7() -> dict:
    import tempfile
    keep, got = S.OUT, {}

    def ask(f):
        try:
            return f()
        except SystemExit:
            return "stops"

    def plant(k: tuple, v: float | None) -> None:
        d = S.OUT / "runs" / name(*k)
        d.mkdir(parents=True)
        curve = {str(e): {"L1": v or 9, "L2": v or 9, "L3": v or 9} for e in range(1, 26)}
        curve |= {"9": {"L1": 29, "L2": 29, "L3": 29}} if v and v > 30 else {}        # one epoch under 30 does not end a run
        (d / "done.json").write_text(json.dumps({"run": d.name, "diverged": None if v else {"epoch": 4, "step": "score"}, "reread_ok": True, "wrong_image_ok": True, "top_ok": True, "top": 25, "miou": curve, "hist": dict.fromkeys(curve, 0.5)}))
    search42 = [(("O_a", a, 1e-4, 42), v) for a, v in zip(ADAPTERS, (None, 45, 42))] + [(("O_a", 1e-3, 5e-4, 42), 41)]
    all_ = search42 + [(("O_a", 1e-3, 1e-4, 43), 45), (("O", 0.0, 1e-4, 42), 53), (("O", 0.0, 1e-4, 43), 54)]
    cases = {"every run came apart": [(("O_a", a, 1e-4, 42), None) for a in (*ADAPTERS, BELOW)], "O_a finished, O not": all_[:-1], "O came apart": all_[:-1] + [(all_[-1][0], None)], "finished": all_, "a second seed at 29": all_[:4] + [(all_[4][0], 29)] + all_[5:]}
    try:
        for case, runs in cases.items():
            with tempfile.TemporaryDirectory() as t:
                S.OUT = Path(t)
                for k, v in runs:
                    plant(k, v)
                r = state()
                got[case] = ["stop" if "stop" in r else "run" if "run" in r else "choice", ask(chosen), ask(matters)]
                if case == "finished":
                    (S.OUT / "averages").mkdir()
                    for big in (0.4, 1.2):
                        for i, n in enumerate(chosen()):
                            for s in SAVES:
                                (S.OUT / "averages" / f"{n}@{s}.json").write_text(json.dumps({"code_sha256": CODE, "moves": big if i == 3 and s == "loss" else -0.2}))
                        got[case].append(matters())
    finally:
        S.OUT = keep
    four = [name("O_a", 1e-3, 1e-4, 42), name("O_a", 1e-3, 1e-4, 43), name("O", 0, 1e-4, 42), name("O", 0, 1e-4, 43)]
    want = {"every run came apart": ["stop", "stops", "stops"], "O_a finished, O not": ["run", "stops", "stops"], "O came apart": ["stop", "stops", "stops"], "a second seed at 29": ["run", "stops", "stops"]}
    ok = all(got[k] == v for k, v in want.items()) and got["finished"][:2] == ["choice", four] and got["finished"][3:] == [False, True]
    return {"ok": ok and all(name(*key(n)) == n for n in four), "ctrl": got["finished"][1] != got["O_a finished, O not"][1], "got": got}


GATES = {"B1": b1, "B2": b2, "B3": b3, "B4": b4, "B5": b5, "B6": b6, "B7": b7}


def cmd_gate(a) -> int:
    import subprocess
    if len(a.only or GATES) > 1:                                                      # one check a process: some swap parts of the loop
        return max(subprocess.run([sys.executable, __file__, "gate", "--only", k]).returncode for k in a.only or GATES)
    import torch
    import terramind_ft as TF
    L.here()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    S.OUT.mkdir(parents=True, exist_ok=True)
    f, k, t = S.OUT / "gate.json", a.only[0], time.time()
    r = json.loads(json.dumps(GATES[k](), default=str))
    res = json.loads(f.read_text()) if f.exists() else {}
    res = {**(res if res.get("code_sha256") == CODE else {"code_sha256": CODE}), k: r | {"seconds": round(time.time() - t)}}
    left = [q for q in GATES if not (res.get(q, {}).get("ok") and res[q].get("ctrl"))]
    TF.put(f, res | {"when": TF.now(), "ok": not left})
    print(k, json.dumps(r), f"{time.time() - t:.0f} s", flush=True)
    print("gate", "PASS" if not left else f"not passed yet: {', '.join(left)}")
    return 0 if r["ok"] and r["ctrl"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("train", "arm", "cost", "averages", "matters", "predict", "gate")}
    for n in ("train", "cost", "averages", "predict"):
        p[n].add_argument("--expect-gpu", required=True)
    for n in ("train", "cost"):
        p[n].add_argument("--arm", choices=("O", "O_a"), required=True)
    p["train"].add_argument("--adapters", type=float, required=True)
    p["train"].add_argument("--decoders", type=float, required=True)
    p["train"].add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    p["train"].add_argument("--smoke", choices=("cpu", "gpu"))
    p["train"].add_argument("--die-after", type=int, default=0)
    for n in ("averages", "predict"):
        p[n].add_argument("--run", required=True)
        p[n].add_argument("--save", choices=SAVES, required=True)
        p[n].add_argument("--try", dest="try_", action="store_true")
    p["predict"].add_argument("--renewed", action="store_true")
    p["gate"].add_argument("--only", nargs="+", choices=tuple(GATES))
    a = ap.parse_args()
    return globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    sys.exit(main())
