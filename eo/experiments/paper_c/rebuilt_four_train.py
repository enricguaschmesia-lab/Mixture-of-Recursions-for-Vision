#!/usr/bin/env python
"""Paper C, C16.TI: TerraMind-B alone on CloudSen12 or PASTIS (C16.T's arm, TA) with one change, its input picture: rebuilt from our tokens (rebuilt_four_make.py). `mor` env.

The rule is in docs/plans/paper_c_c16_scaling.md, "C16.TI". Everything but the picture is C16.T's (terramind_four.py, frozen, imported and not edited): network, first weights, decoders, examples and
their order, updates, loss, schedule, both saves, scores. Arms: TI1 (normal tokens, one decode), TIF (finer tokens), TI4 (normal tokens, the mean of four decodes).
A picture is rebuilt unturned on its own grid; the plan's turn is applied to it and to TA's label alike, and TA's enlargement of PASTIS's 128 pixels follows, in standardized units.
Names replaced in the frozen module: F.Data, F.standard, F.CODE and F.RUNS.
    train --task T --arm A --seed S       one run at TA's rate, resumable (terramind_four.cmd_train)
    gate  [--only P1 ...]                 P1, P2, P4, P5, P7 (P3 is the maker's, P6 the read's); CPU, on the maker's few views

GATES, each with a control that must fail
P1  with the true pixels in the store the network's inputs are TA's, for each task and all 8 turns (controls: the next picture's; one turn further)
P2  every view that a plan of seeds 42 to 44 draws, and every validation view, finds its own picture and TA's label (control: a place outside is refused; another picture's differs)
P4  the first weights and the examples' hash are those of TA's stored runs (control: another seed)
P5  a 4-update CPU run, stopped and resumed, ends where an uninterrupted one does (controls: another seed; another arm)
P7  test cannot be opened, no other rate, seed or arm starts, TI4 on clouds refuses, and so do the stand-in's pictures in a real run (control: validation opens, TIF's setting is accepted)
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
OUT = Path(os.environ.get("TI_OUT", "/data/enric/reports/paper_c/thread1/tm_shared/tmft4_rebuilt"))
sys.path.insert(0, str(HERE))
import numpy as np                                                            # noqa: E402
import terramind_four as F                                                    # noqa: E402

F_FROZEN = "b86432a8"                                                         # C16.TO's and C16.TOF's; what `train` uses is TA's own version, character for character (its gate G11)
if not F.CODE.startswith(F_FROZEN):
    raise SystemExit(f"terramind_four.py is {F.CODE[:12]}, not the frozen {F_FROZEN}")
ME = F.sha(__file__)
CODE = f"{F.CODE[:12]}+{ME}"
IMG = Path(os.environ.get("TI_IMG", "/data/enric/data/tmft4/rebuilt"))
TASKS, SEEDS, ARMS = ("cloudsen12", "pastis"), F.SEEDS, ("TI1", "TIF", "TI4")
RATE = {"cloudsen12": 5e-5, "pastis": 2e-5}                                   # TA's chosen ones, no search
SIDE, FRAMES = {"cloudsen12": 224, "pastis": 128}, {"cloudsen12": 1, "pastis": 7}
NOW = {"arm": "TI1", "smoke": None}
Data0, standard0 = F.Data, F.standard                                         # TA's own, for the gates


class Pictures(Data0):
    """TA's data with another picture: (12, 224, 224) a cut, (7, 12, 128, 128) a series, standardized; turned like the label."""

    def __init__(self, split: str, tasks=TASKS):
        super().__init__(split, tasks)
        self.img, self.place, self.meta = {}, {}, {}
        for t in tasks:
            d = IMG / f"{t}_{split}"
            self.meta[t] = m = json.loads((d / f"{NOW['arm']}.json").read_text())
            if (m["few"] or m["fake"]) and NOW["smoke"] != "cpu":
                raise SystemExit(f"{d}: the CPU checks' few pictures")
            w, a = np.load(d / "places.npy"), F.Array(d / f"{NOW['arm']}.npy")
            shape = (*((7,) if t == "pastis" else ()), 12, SIDE[t], SIDE[t])
            if F.sha(d / "places.npy") != m["places_sha256"] or a.n != len(w) != 0 or a.shape != shape or (d / f"{NOW['arm']}.npy").stat().st_size != m["bytes"] or not (m["error"]["ok"] or m["fake"]):
                raise SystemExit(f"{d}: not the files its record names")
            self.img[t], self.place[t] = a, {tuple(map(int, q)): i for i, q in enumerate(w)}

    def picture(self, t: str, row: int, y0: int = 0, x0: int = 0) -> np.ndarray:
        return self.img[t].read(self.place[t][int(row), int(y0), int(x0)])    # a place that was not rebuilt is a KeyError

    def label(self, t: str, row: int, y0: int = 0, x0: int = 0) -> np.ndarray:
        i = self.at[t][int(row)]
        return self.y[t].read(i, y0, y0 + 224)[:, x0:x0 + 224] if t == "cloudsen12" else self.y[t].read(i)

    def item(self, t: str, row: int, k: int = 0, y0: int = 0, x0: int = 0):
        from eo.geobench.s2 import dihedral
        y0, x0 = int(y0), int(x0)
        return dihedral(self.picture(t, row, y0, x0), int(k)), dihedral(self.label(t, row, y0, x0), int(k))


def standard_rebuilt(t: str, x):
    """The pictures are standardized already; PASTIS's are enlarged as TA's (one bilinear step), dates side by side."""
    from eo.geobench import s2 as G
    return {"S2L2A": G.resample(x.flatten(0, 1).float()) if t == "pastis" else x.float()}


F.Data, F.standard, F.CODE = Pictures, standard_rebuilt, CODE


def runs(arm: str) -> Path:
    return OUT / arm / "runs"


def allowed(a) -> None:
    """Which run may start: TA's rates and seeds only; TI4 on clouds after the read's yes and its own go."""
    if a.task not in TASKS or a.seed not in SEEDS or a.arm not in ARMS:
        raise SystemExit("not a run of this rule")
    if a.arm == "TI4" and a.task == "cloudsen12" and a.smoke != "cpu":
        r, g = OUT / "read_val.json", OUT / "GO_TI4"
        if not r.exists() or not json.loads(r.read_text()).get("ti4_may_run", {}).get(a.task):
            raise SystemExit("TI4 on clouds refused: the read does not allow it")
        if not g.exists() or CODE not in g.read_text():
            raise SystemExit("TI4 on clouds refused: it needs its own go, with this code")


def cmd_train(a) -> int:
    allowed(a)
    NOW.update(arm=a.arm, smoke=a.smoke)
    F.RUNS, t = runs(a.arm), a.task
    q = argparse.Namespace(tasks=t, lr=RATE[t], seed=a.seed, form="mean", smoke=a.smoke, expect_gpu=a.expect_gpu, die_after=a.die_after, weights=None, miswire=None, miswire_from=None)
    r = F.cmd_train(q)
    f = F.RUNS / F.run_name(t, q.lr, a.seed, "mean", a.smoke) / "done.json"
    d = json.loads(f.read_text()) if f.exists() else {"ti": None}
    if "ti" not in d:
        d["ti"] = {"code": CODE, "arm": a.arm, "pictures": {s: json.loads((IMG / f"{t}_{s}" / f"{a.arm}.json").read_text()) for s in ("train", "val")}}
        F.put(f, d)
    return r


# ------------------------------------------------------------------------------------------------------ the gates
def few_views(t: str, split: str) -> np.ndarray:
    """(n, 3) the few places the maker's CPU run rebuilt."""
    return np.load(IMG / f"{t}_{split}" / "places.npy")


def p1() -> dict:
    import torch
    from eo.geobench import s2 as G
    NOW.update(arm="TI1", smoke="cpu")
    r = {}
    for t in TASKS:
        D, T0 = Pictures("val", (t,)), Data0("val", (t,))
        w = few_views(t, "val")[:3]

        class True_:                                                          # the true pixels, on their own grid, in the store's units
            @staticmethod
            def read(i):
                x = torch.from_numpy(T0.item(t, int(few_views(t, "val")[i][0]), 0, *map(int, few_views(t, "val")[i][1:]))[0][None])
                x = G.assemble_pastis(x.flatten(0, 1).float(), G.CHOSEN_IMPUTATION) if t == "pastis" else G.fill_nodata(x.float())[0]
                z = G.standardize(x).numpy()
                return z if t == "pastis" else z[0]
        D.img[t] = True_
        far = lambda u, v: float((u - v).abs().max())
        got, want, further, nxt = [], [], [], []
        for k in range(8):
            a = lambda S, kk, shift=0: torch.from_numpy(np.stack([S.item(t, int(q[0]), kk, int(q[1]), int(q[2]))[0] for q in np.roll(w, shift, 0)]))
            got.append(standard_rebuilt(t, a(D, k))["S2L2A"]), want.append(standard0(t, a(T0, k))["S2L2A"])
            further.append(standard0(t, a(T0, (k + 1) % 8))["S2L2A"]), nxt.append(standard0(t, a(T0, k, 1))["S2L2A"])
        r[t] = {"far": max(map(far, got, want)), "ctrl, one turn further": min(map(far, got, further)), "ctrl, the next picture": min(map(far, got, nxt)), "shape": list(got[0].shape)}
    return {"ok": all(v["far"] < 2e-3 for v in r.values()), "ctrl": all(min(v["ctrl, one turn further"], v["ctrl, the next picture"]) > 0.1 for v in r.values()), **r}


def p2() -> dict:
    """The places come from the maker's own list for the whole set; the pictures behind them are checked on the few."""
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    code = (f"import sys, json; sys.path.insert(0, {str(HERE)!r}); import numpy as np, rebuilt_four_make as M\n"
            "for t in M.TASKS:\n for s in M.SPLITS:\n  np.save(sys.argv[1] + f'/{t}_{s}.npy', M.places(t, s))")
    import tempfile
    r = {}
    with tempfile.TemporaryDirectory(dir=os.environ.get("TI_TMP", "/data/enric/tmp")) as d:
        subprocess.run([sys.executable, "-c", code, d], check=True, env=env, capture_output=True)
        c = [F.COLS.index(k) for k in ("row", "y0", "x0")]
        for t in TASKS:
            have = {s: set(map(tuple, np.load(f"{d}/{t}_{s}.npy").tolist())) for s in ("train", "val")}
            plan = {s: set(map(tuple, F.Examples(s).p[t][:, c].tolist())) for s in SEEDS}
            val = {tuple(map(int, (q[0], q[2], q[3]))) for b in F.val_batches(t, np.load(F.PACK / f"{t}_val_rows.npy")) for q in b[t]}
            r[t] = {"train": len(have["train"]), "val": len(have["val"]), "all drawn are there": all(p <= have["train"] for p in plan.values()), "validation is there": val == have["val"],
                    "nothing else": have["train"] == set.union(*plan.values()), "one seed's alone would not do": not plan[42] >= have["train"] or len(plan[42]) == len(have["train"])}
    NOW.update(arm="TI1", smoke="cpu")
    for t in TASKS:
        for s in ("train", "val"):
            D, T0, w = Pictures(s, (t,)), Data0(s, (t,)), few_views(t, s)
            same = all(np.array_equal(D.item(t, q[0], k, q[1], q[2])[1], T0.item(t, q[0], k, q[1], q[2])[1]) for i, q in enumerate(w[:8].tolist()) for k in (i % 8, (i + 3) % 8))
            other = np.mean([np.array_equal(D.item(t, *a)[0], D.item(t, *b)[0]) for a, b in zip([(q[0], 0, q[1], q[2]) for q in w.tolist()], [(q[0], 0, q[1], q[2]) for q in np.roll(w, 1, 0).tolist()])])
            gone = False
            try:
                D.picture(t, 10 ** 7)
            except KeyError:
                gone = True
            r[t] |= {f"{s}: labels are TA's": same, f"{s}: a place outside is refused": gone, f"{s}: ctrl, the next picture is the same": float(other)}
    return {"ok": all(v["all drawn are there"] and v["validation is there"] and v["nothing else"] and v["train: labels are TA's"] and v["val: labels are TA's"] for v in r.values()),
            "ctrl": all(v[f"{s}: a place outside is refused"] and v[f"{s}: ctrl, the next picture is the same"] == 0 for v in r.values() for s in ("train", "val")), **r}


def stored(t: str, s: int) -> dict:
    d = Path(os.environ.get("TI_TA", "/data/enric/reports/paper_c/thread1/tm_shared/tmft4")) / "runs" / F.run_name(t, RATE[t], s, "mean") / "done.json"
    return json.loads(d.read_text())


def seen(t: str, s: int) -> str:
    """The examples' running hash of a whole run, as terramind_four.cmd_train keeps it."""
    import hashlib
    X, h = F.Examples(s), hashlib.sha256().hexdigest()
    for u in range(F.U):
        h = hashlib.sha256((h + hashlib.sha256(X.at(t, u).tobytes()).hexdigest()).encode()).hexdigest()
    return h


def p4() -> dict:
    r = {t: {s: {"first": F.net_hash(F.build((t,), s)), "seen": seen(t, s)} for s in SEEDS} for t in TASKS}
    ta = {t: {s: stored(t, s) for s in SEEDS} for t in TASKS}
    same = lambda t, s, q: r[t][s]["first"] == ta[t][q]["init_sha256"] and r[t][s]["seen"] == ta[t][q]["seen"][t]
    either = lambda t, s, q: r[t][s]["first"] == ta[t][q]["init_sha256"] or r[t][s]["seen"] == ta[t][q]["seen"][t]
    return {"ok": all(same(t, s, s) for t in TASKS for s in SEEDS), "ctrl": not any(either(t, 42, 43) for t in TASKS), "first": {t: {s: v["first"][:12] for s, v in q.items()} for t, q in r.items()}}


def tiny(tag: str, t: str, arm: str, seed: int = 42, die: int = 0) -> dict:
    """A 4-update CPU run in its own process and folder, two examples an update."""
    import shutil
    d = OUT / "gate_runs" / tag
    if d.exists():
        shutil.rmtree(d)                                                      # this gate's own folder
    env = {**os.environ, "TI_OUT": str(d), "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "3"), "PYTHONDONTWRITEBYTECODE": "1"}
    go = lambda *x: subprocess.run([sys.executable, __file__, "train", "--task", t, "--arm", arm, "--seed", str(seed), "--smoke", "cpu", *x], env=env, capture_output=True, text=True)
    if die:
        z = go("--die-after", str(die))
        assert z.returncode == 9, z.stderr[-1500:]
    z = go()
    assert z.returncode == 0, z.stderr[-1500:]
    r = json.loads(next(d.glob("*/runs/*/done.json")).read_text())
    r["resumed"] = "resumed after" in z.stdout
    for f in d.glob("*/runs/*/*.pt"):
        f.unlink()
    return r


def p5() -> dict:
    t = "cloudsen12"
    a, b, c, e, p = tiny("alone", t, "TIF"), tiny("resumed", t, "TIF", die=2), tiny("seed43", t, "TIF", seed=43), tiny("ti1", t, "TI1"), tiny("crops", "pastis", "TI4")
    return {"ok": a["final_sha256"] == b["final_sha256"] and b["resumed"] and not a["resumed"] and a["init_sha256"] == e["init_sha256"] == stored(t, 42)["init_sha256"] and a["seen"] == e["seen"]
            and all(q[s]["reread_ok"] for q in (a, p) for s in ("final", "lowest_loss")) and all(q["code_sha256"] == CODE and all(q["moved"].values()) for q in (a, p)) and p["init_sha256"] == stored("pastis", 42)["init_sha256"],
            "ctrl": a["final_sha256"] != c["final_sha256"] and a["final_sha256"] != e["final_sha256"] and a["init_sha256"] != c["init_sha256"], "record": {k: v for k, v in a["ti"].items() if k != "pictures"}}


def p7() -> dict:
    def refused(f, *e):
        try:
            f()
        except e:
            return True
        return False
    ask = lambda **k: argparse.Namespace(**{**dict(task="cloudsen12", arm="TIF", seed=42, smoke=None), **k})

    def real():
        NOW.update(arm="TI1", smoke=None)
        Pictures("val", ("cloudsen12",))
    NOW.update(arm="TI1", smoke="cpu")
    r = {"test data": refused(lambda: Pictures("test", ("cloudsen12",)), F.TestSplit), "another seed": refused(lambda: allowed(ask(seed=45)), SystemExit), "another task": refused(lambda: allowed(ask(task="ben")), SystemExit),
         "another arm": refused(lambda: allowed(ask(arm="TI2")), SystemExit), "TI4 on clouds": refused(lambda: allowed(ask(arm="TI4")), SystemExit), "the few pictures in a real run": refused(real, SystemExit),
         "a rate": "--lr" not in subprocess.run([sys.executable, __file__, "train", "--help"], capture_output=True, text=True).stdout}
    NOW.update(arm="TI1", smoke="cpu")
    return {"ok": all(r.values()), "ctrl": not refused(lambda: allowed(ask()), SystemExit) and not refused(lambda: allowed(ask(arm="TI4", task="pastis")), SystemExit) and not refused(lambda: Pictures("val", ("cloudsen12",)), Exception), **r}


GATES = {"P1": p1, "P2": p2, "P4": p4, "P5": p5, "P7": p7}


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
    s = q.add_parser("train")
    s.add_argument("--task", choices=TASKS, required=True)
    s.add_argument("--arm", choices=ARMS, required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--smoke", choices=("cpu", "gpu", "cost"))
    s.add_argument("--expect-gpu", default="none")
    s.add_argument("--die-after", type=int, default=0)
    s = q.add_parser("gate")
    s.add_argument("--only", nargs="+", choices=sorted(GATES))
    a = p.parse_args()
    return {"train": cmd_train, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
