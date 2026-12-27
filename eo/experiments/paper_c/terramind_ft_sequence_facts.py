#!/usr/bin/env python
"""Paper C: MM-5B's side of the sentence on both datasets (plan, Sections 28.8 and 32.4). terramind_ft_sequence.py's arm in the numbers that terramind_ft_sequence_reben_read.py asks for. That
script holds the rule and the words; here are numbers only. The arm's own code, runs, counts and read stay as they are, and no test crop is opened again.

    look    --seed 42           CPU   while the arm trains: do the written codes that were kept give the scores its log shows? (about 15 minutes for one epoch)
    epochs  --expect-gpu CARD   card  selection crops: the sequence's epochs from the kept codes, and both saves of the codes named apart, computed once more -> epochs32.json (about 25 minutes)
    facts                       CPU   facts32.json, once the arm is read
    gate    [--only F1]         CPU   F1 and F2, each with a control that must fail
An epoch counts only if its maps give the three scores that the run recorded for it.
F1  a made-up training's writings: each is found for its epoch, another image's, an unfinished one and another version's are left out, and the counts are a plain loop's (control: scores that were changed)
F2  the numbers taken from a read are those of its own counts, in the other arm's sign where needed (control: a read with one number changed, and the arms exchanged)
"""
import argparse
import functools
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                                    # noqa: E402
import terramind_ft_sequence as Q                                                     # noqa: E402

K, S, LV, SAVES, SEEDS, DRAWS, OUT = Q.K, Q.S, Q.LV, Q.SAVES, Q.SEEDS, Q.DRAWS, Q.OUT
CODE = hashlib.sha256((hashlib.sha256(Path(__file__).read_bytes()).hexdigest() + Q.CODE).encode()).hexdigest()
KEPT = Path(os.environ.get("TMFT_SEQ_KEPT", str(Q._B / "sequence_epochs")))           # what keep_epochs.py kept
STAND_IN = Q._B / "sequence_facts" / "stand_in"                                       # F2: a read and its counts from a rehearsal of the arm's read on other arms' maps
SAME, NEAR = 0.02, 0.1                                                                # mIoU points: an epoch's maps against its recorded scores; the codes named apart, once more, against theirs
SIDE = {"code": "codes named apart", "lin": "three linear layers"}


# -------------------------------------------------------------------------------------------------- the selection crops
def selection(TF, few: int = 0) -> tuple:
    """The selection crops as the arm scores them: data, their views, their image tokens, their L3 labels."""
    import torch
    D = TF.Data("tokens")
    v = np.sort(D.v.view[D.v.split == "val"].to_numpy())
    v = v[::few] if few else v
    return D, v, np.stack([D.image(i)[0] for i in v]).astype(np.int64), torch.from_numpy(np.stack([D.label(i) for i in v]))


def writings(folder: Path, image) -> tuple:
    """The kept writings of one training on these crops, oldest first: (name, codes (n, 3, 196)). And how many others there were, by reason."""
    out, other = [], {"another image": 0, "not finished": 0, "another version": 0}
    for d in sorted((q for q in folder.glob("*") if (q / "job.json").exists()), key=lambda q: (q / "job.json").stat().st_mtime):
        job = json.loads((d / "job.json").read_text())
        if job["code_sha256"] != Q.CODE:
            other["another version"] += 1
            continue
        x = np.load(d / "crops.npz")["image"] if (d / "crops.npz").exists() else None
        f = [d / f"{i}.npz" for i in range(0, len(x), job["n"])] if x is not None else []
        if x is None or not all(q.exists() for q in f):
            other["not finished"] += 1
        elif x.shape != image.shape or (x != image).any():
            other["another image"] += 1
        else:
            c = np.concatenate([np.load(q)["codes"] for q in f])[:, 0].astype(np.int64)
            if c.shape != (len(x), 3, 196):
                raise SystemExit(f"{d}: {c.shape}")
            out.append((d.name, c))
    return out, other


def counts(maps: dict, y, par: dict) -> list:
    """Labelled pixels; those with a level wrong, contradicting the tree among them; those with L3 wrong, contradicting among them."""
    import torch
    out = torch.zeros(5, dtype=torch.long)
    for i in range(0, len(y), 64):
        t, (a, b, c) = y[i:i + 64].long(), (maps[k][i:i + 64].long() for k in LV)
        on = t > 0
        w3 = on & (c != t)
        w, x = w3 | (on & ((a != par[1][t]) | (b != par[2][t]))), (par[1][c] != a) | (par[2][c] != b)
        out += torch.stack([q.sum() for q in (on, w, w & x, w3, w3 & x)]).cpu()
    return out.tolist()


def scored(TF, codes: dict, y, par: dict, draw) -> tuple:
    """Codes as maps -> their three scores, as the loop makes them, and the counts."""
    maps = {k: draw(codes[k], k) for k in LV}
    return {f"L{k}": float(TF.score(K.confusion(maps[k], y, par, k))) for k in LV}, counts(maps, y, par)


def matched(recorded: dict, got: dict, tol: float = SAME) -> dict:
    """recorded: epoch -> its three scores. got: writing -> its three. -> epoch -> the first writing that gives them."""
    out = {}
    for w, s in got.items():
        e = [e for e, m in recorded.items() if max(abs(m[q] - s[q]) for q in s) <= tol]
        if len(e) > 1:
            raise SystemExit(f"epochs {e} have the same three scores")
        if e:
            out.setdefault(e[0], w)
    return out


def of_training(TF, folder: Path, recorded: dict, image, y, par: dict, draw, tol: float = SAME) -> dict:
    """epoch -> its scores and counts, for every epoch whose written codes were kept."""
    kept, other = writings(folder, image)
    got = {n: scored(TF, {k: c[:, j] for j, k in enumerate(LV)}, y, par, draw) for n, c in kept}
    at = matched(recorded, {n: s for n, (s, _) in got.items()}, tol)
    return {"epochs": {e: {"writing": w, "scores": got[w][0], "recorded": recorded[e], "counts": got[w][1]} for e, w in sorted(at.items())}, "missing": sorted(set(recorded) - set(at)),
            "other writings": other | {"no epoch's scores": len(got) - len(set(at.values()))}}


def parents(TF, dev: str) -> dict:
    import torch
    return {k: torch.from_numpy(v.astype(np.int64)).to(dev) for k, v in TF.parents().items()}


def cmd_look(a) -> int:
    """The epochs so far, by the scores in the arm's log (one decimal)."""
    TF = Q.O_CODE["swap"]()
    lr = Q.code_arm()["lr"]
    log, rec, on = Path(a.log).read_text(errors="replace").splitlines(), {}, False
    for x in log:
        if " start " in x:
            on = f"start train --lr {lr:g} --seed {a.seed} " in x
        m = re.match(r"epoch (\d+): .*best code mIoU L1 ([\d.]+) L2 ([\d.]+) L3 ([\d.]+)", x)
        if on and m:
            rec[int(m[1])] = {f"L{k}": float(m[k + 1]) for k in LV}
    step = Q.plan()["selection_step"]
    _, _, image, y = selection(TF)
    r = of_training(TF, KEPT / f"train_{lr}_{a.seed}", rec, image[::step], y[::step], parents(TF, "cpu"), K.Maps("cpu", 2), 0.051)
    print(json.dumps(r, indent=1))
    ok = bool(r["epochs"]) and not r["missing"]
    print("the kept codes give every epoch's scores" if ok else "NOT every epoch's scores were found")
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------------- epochs32.json
def gated() -> None:
    g = json.loads((OUT / "gate_facts.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the checks have not passed on this version")


def once_more(TF, D, v, y, par: dict, draw, run: str, save: str, dev: str, step: int, recorded: bool = True) -> dict:
    """The codes named apart, computed again at one save: the scores on all crops must be the recorded ones; the counts are on the crops that the sequence was scored on."""
    import torch
    rd = Q.O_CODE["out"] / "runs" / run
    d = json.loads((rd / "done.json").read_text())
    f, e = rd / d[f"{Q.FILE[save]}_file"], d["top"] if save == "score" else d["best"]["epoch"]
    if TF.sha(f) != d[f"{Q.FILE[save]}_sha256"]:
        raise SystemExit("the saved weights are not the run's")
    m = Q.O_CODE["network"](TF, d["cfg"]["seed"], pretrained=False)
    m.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    c = K.sweep(TF, m.to(dev).eval(), D, v, v, dev, TF.BATCH if dev == "cuda" else 4, d["cfg"]["seed"])["best"]
    maps = {k: draw(c[k], k) for k in LV}
    s, r = {f"L{k}": float(TF.score(K.confusion(maps[k], y, par, k))) for k in LV}, d["miou"][str(e)]
    if recorded and max(abs(s[q] - r[q]) for q in s) > NEAR:
        raise SystemExit(f"{run}@{save}: {s} once more, {r} recorded")
    return {"epoch": e, "scores": s, "recorded": r, "counts": counts({k: q[::step] for k, q in maps.items()}, y[::step], par)}


def cmd_epochs(a) -> int:
    gated()
    TF = Q.O_CODE["swap"]()
    gpu, step, lr = TF.PX.card(a.expect_gpu), Q.plan()["selection_step"], Q.code_arm()["lr"]
    D, v, image, y = selection(TF)
    y, par, draw, t = y.to("cuda"), parents(TF, "cuda"), K.Maps("cuda"), time.time()
    res = {"seq": {}, "code": {}}
    for s, run in zip(SEEDS, Q.chosen()):
        d = json.loads((OUT / "runs" / run / "done.json").read_text())
        r = of_training(TF, KEPT / f"train_{lr}_{s}", {int(e): q for e, q in d["miou"].items()}, image[::step], y[::step], par, draw)
        res["seq"][s] = {"run": run, "at": {"score": d["top"], "loss": d["best"]["epoch"]}} | r
        print(run, f"{len(r['epochs'])} of {len(d['miou'])} epochs, other writings {r['other writings']}, {time.time() - t:.0f} s", flush=True)
    for s, run in zip(SEEDS, Q.code_runs()):
        res["code"][s] = {"run": run} | {sv: once_more(TF, D, v, y, par, draw, run, sv, "cuda", step) for sv in SAVES}
        print(run, {sv: res["code"][s][sv]["counts"] for sv in SAVES}, f"{time.time() - t:.0f} s", flush=True)
    TF.put(OUT / "epochs32.json", res | {"when": TF.now(), "gpu": gpu, "code_sha256": CODE, "arm_code_sha256": Q.CODE, "selection_step": step})
    return 0


# -------------------------------------------------------------------------------------------------------- facts32.json
turned = lambda c: {"terramind": c["ours"], "ours": c["terramind"], "seeds": c["seeds"][::-1], "difference": -c["difference"], "ci": [-c["ci"][1], -c["ci"][0]], "largest_seed_gap": c["largest_seed_gap"], "over_gaps": c["over_gaps"]}
point = lambda c: (100 * c[3] / c[0], 100 * c[4] / max(c[3], 1))                      # % of the labelled pixels with L3 wrong, and of those % that contradict the tree


def numbers(read: dict, folder: Path, sv: str, lin_counts: bool = True) -> dict:
    """side -> what the rule asks of one save, one sequence minus that side. The contradictions, the pixels with a level wrong and the scores are the read's own; the pixels right at L3 come from its
    counts, and with them the read's contradictions are made once more and must be the same. lin_counts: whether the linear layers' counts are of the same crops (not so in F2's stand-in)."""
    import terramind_ft_read as RD
    W, r, runs = RD.R.boot_weights(RD.SCENES), read["saves"][sv], read["runs"]

    @functools.lru_cache(None)
    def z(arm: str, run: str, way: str) -> dict:
        x = np.load(folder / "counts" / f"{arm}__{run}@{sv}__{way}.npz")
        if str(x["code"]) != read["code_sha256"]:
            raise SystemExit(f"{arm} {run} {way}: counted by another version than the read's")
        return {"bad": x["bad"], "lab": x["lab"]}
    n = read["plan"]["draws"][sv]
    ways = {("seq", "best"): ["best"], ("seq", "draw"): [f"draw{j}" for j in range(n)], ("code", "best"): ["best"], ("lin", "best"): ["best"]} | ({("code", "draw"): [f"draw{j}" for j in range(n)]} if n == DRAWS else {})
    share = lambda top, below: (100 * top.sum() / below.sum(), 100 * (W @ top) / (W @ below))
    over = lambda q: (float(np.mean([x[0] for x in q])), np.mean([x[1] for x in q], 0))
    who = {"seq": runs["seq"], "code": runs["codes"], "lin": runs["lin"]}
    m = {k: RD.mean([{"con": over([share(x["bad"][:, 3], x["bad"][:, 2]) for x in q]), "right3": over([tuple(100 - v for v in share(x["bad"][:, 2], x["lab"])) for x in q])}
                     for run in who[k[0]] for q in [[z(k[0], run, w) for w in ws]]]) for k, ws in ways.items()}
    out = {}
    for s, name in SIDE.items():
        C = {w: c for w, c in r["C"][name].items() if w in ("best", "draw")}
        side = lambda w: (s, "best") if s == "lin" else (s, w)
        for w, c in C.items():
            again = RD.compare(m["seq", w], m[side(w)], "con")
            if (s == "code" or lin_counts) and max(abs(again[q] - c[q]) for q in ("terramind", "ours", "difference", "largest_seed_gap")) + float(np.abs(np.subtract(again["ci"], c["ci"])).max()) > 1e-6:
                raise SystemExit(f"{name}, {w}, {sv}: the counts give {again['difference']:.4f} {again['ci']}, the read has {c['difference']:.4f} {c['ci']}")
        t = r["scores"][{"code": "codes apart minus one after another", "lin": "classes minus one after another"}[s]]["best"]
        out[s] = {"C": C, "acc": {q: turned(t[q]) for q in ("miou1", "miou2", "miou3")} | {"right3": RD.compare(m["seq", "best"], m[s, "best"], "right3")},
                  "wrong": {f"{x} | {w}": r["wrong"][f"{'seq' if x == 'seq' else name} | {w}"] for x in ("seq", s) for w in C},
                  "wrong3": {f"{x} | {w}": 100 - m[("seq", w) if x == "seq" else side(w)]["right3"]["point"] for x in ("seq", s) for w in C}}
    return out


def curves(ep: dict, sv: str):
    """The sequence's epochs up to the one that is read, a list a seed, and the codes named apart as they are read. None if the epoch that is read was not kept."""
    seq = [[point(q["epochs"][e]["counts"]) for e in sorted(q["epochs"], key=int) if int(e) <= q["at"][sv]] for q in ep["seq"].values()]
    if any(str(q["at"][sv]) not in {str(e) for e in q["epochs"]} for q in ep["seq"].values()):
        return None
    return {"seq": seq, "side": [[point(q[sv]["counts"])] for q in ep["code"].values()]}


def cmd_facts(a) -> int:
    import terramind_ft as TF
    gated()
    f, g = OUT / "read.json", OUT / "epochs32.json"
    read, ep = json.loads(f.read_text()), json.loads(g.read_text()) if g.exists() else None
    if read["code_sha256"] != Q.CODE or (ep and (ep["code_sha256"] != CODE or ep["arm_code_sha256"] != Q.CODE or [ep["seq"][str(s)]["run"] for s in SEEDS] != read["runs"]["seq"] or [ep["code"][str(s)]["run"] for s in SEEDS] != read["runs"]["codes"])):
        raise SystemExit("the read or the epochs are another version's, or of other runs")
    res = {sv: numbers(read, OUT, sv) for sv in SAVES}
    for sv in SAVES:
        res[sv]["code"]["curves"], res[sv]["lin"]["curves"] = curves(ep, sv) if ep else None, None      # the plan checks equal accuracy on MM-5B against codes named apart only (28.8)
    TF.put(OUT / "facts32.json", {"when": TF.now(), "code_sha256": CODE, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "arm_code_sha256": Q.CODE, "read_sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "epochs_sha256": hashlib.sha256(g.read_bytes()).hexdigest() if ep else None,
                                  "keeps": read["keeps"], "saves": res})
    print(json.dumps(res, indent=1))
    return 0


# ---------------------------------------------------------------------------------------------------------- the checks
def f1() -> dict:
    import tempfile
    import terramind_ft_among_wrong as AW
    TF = Q.O_CODE["swap"]()
    _, v, image, y = selection(TF, 160)                                               # 12 crops
    par, draw, g, n, T = parents(TF, "cpu"), K.Maps("cpu", 2), np.random.default_rng(7), 5, K.Codes(TF.PX.TOK)
    truth = np.stack([np.asarray(T(v, k)).reshape(len(v), 196) for k in LV], 1).astype(np.int64)
    recorded, plain, said = {}, {}, {}
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        def put(name: str, codes, x, version: str = Q.CODE, but: int = -1):
            d = Path(tmp) / name
            d.mkdir()
            (d / "job.json").write_text(json.dumps({"n": n, "code_sha256": version}))
            np.savez(d / "crops.npz", image=x)
            for i in range(0, len(x), n):
                if i != but:
                    np.savez(d / f"{i}.npz", codes=codes[i:i + n, None].astype(np.uint16), seconds=0.0, GB=0.0)
            os.utime(d / "job.json", (len(said), len(said)))
            said[name] = codes
        for e, part in enumerate((0.7, 0.4, 0.2), 1):                                 # that share of the cells takes another crop's code
            c = np.where(g.random((len(v), 1, 196)) < part, np.roll(truth, 1, 0), truth)
            put(f"epoch{e}", c, image)
            maps = [draw(c[:, j], k).numpy() for j, k in enumerate(LV)]
            recorded[e] = {f"L{k}": float(TF.score(K.confusion(__import__("torch").from_numpy(maps[j]), y, par, k))) for j, k in enumerate(LV)}
            q = [AW.masks(tuple(x[i] for x in maps), y[i].numpy()) for i in range(len(v))]
            plain[e] = [int((y > 0).sum())] + [int(sum(f(x) for x in q)) for f in (lambda x: x[0].sum(), lambda x: (x[0] & x[1]).sum(), lambda x: x[2].sum(), lambda x: (x[2] & x[1]).sum())]
        put("other image", truth, np.roll(image, 1, 0))
        put("half done", truth, image, but=5)
        put("old", truth, image, "0")
        r = of_training(TF, Path(tmp), recorded, image, y, par, draw)
        bent = {e: {q: x + 0.5 * (e == 2) for q, x in m.items()} for e, m in recorded.items()}
        c = of_training(TF, Path(tmp), bent, image, y, par, draw)
    ok = {e: (q["writing"], q["counts"]) for e, q in r["epochs"].items()} == {e: (f"epoch{e}", plain[e]) for e in recorded} and r["other writings"] == {"another image": 1, "not finished": 1, "another version": 1, "no epoch's scores": 0} and not r["missing"]
    run = Q.code_runs()[0]                                                            # and the codes named apart once more, on 3 of the crops: only that every step works
    D = TF.Data("tokens")
    walk = once_more(TF, D, v[::4], y[::4], par, draw, run, "score", "cpu", 1, recorded=False)
    return {"ok": bool(ok) and len(walk["counts"]) == 5 and walk["counts"][0] == int((y[::4] > 0).sum()), "ctrl": c["missing"] == [2] and c["other writings"]["no epoch's scores"] == 1, "epochs": {e: q["counts"] for e, q in r["epochs"].items()}, "scores": recorded, "walk": walk}


def f2() -> dict:
    read = json.loads((STAND_IN / "read.json").read_text())
    same, diff = [], []
    for sv in SAVES:
        x, r = numbers(read, STAND_IN, sv, lin_counts=False), read["saves"][sv]
        for s, name in SIDE.items():
            t, part = r["scores"][{"code": "codes apart minus one after another", "lin": "classes minus one after another"}[s]]["best"], r["a level wrong and L3 wrong, %"]
            a = x[s]["acc"]["miou3"]
            same += [abs(a["difference"] + t["miou3"]["difference"]) < 1e-9, a["ci"][0] <= a["difference"] <= a["ci"][1], abs(a["terramind"] - np.mean(r["seeds"]["best"]["miou3"])) < 1e-9,
                     abs(a["ours"] - np.mean(r["seeds"]["code best" if s == "code" else "lin"]["miou3"])) < 1e-9, set(x[s]["C"]) == ({"best", "draw"} if s == "lin" or read["plan"]["draws"][sv] == DRAWS else {"best"})]
            if s == "code":                                                           # the pixels right at L3 against the read's own share of pixels wrong at L3
                same += [abs(x[s]["acc"]["right3"]["terramind"] - (100 - part["best"][1])) < 0.2, abs(x[s]["wrong3"]["code | best"] - part["code best"][1]) < 0.2]
                diff.append(abs(x[s]["acc"]["right3"]["terramind"] - (100 - part["code best"][1])))
    bent = json.loads(json.dumps(read))
    bent["saves"]["score"]["C"][SIDE["code"]]["best"]["difference"] += 0.01
    turn = json.loads(json.dumps(read))
    turn["runs"]["seq"], turn["runs"]["codes"] = read["runs"]["seq"], read["runs"]["seq"]
    refused = 0
    for q in (bent, turn):
        try:
            numbers(q, STAND_IN, "score", lin_counts=False)
        except (SystemExit, FileNotFoundError):
            refused += 1
    return {"ok": all(same), "ctrl": refused == 2 and max(diff) > 0.3, "checks": len(same), "failed": [i for i, q in enumerate(same) if not q], "pixels right at L3, the wrong arm's": diff}


CHECKS = {"F1": f1, "F2": f2}


def cmd_gate(a) -> int:
    import terramind_ft as TF
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    f = OUT / "gate_facts.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    res = res if res.get("code_sha256") == CODE else {}
    for k in a.only.split("+") if a.only else CHECKS:
        t = time.time()
        res[k] = json.loads(json.dumps(CHECKS[k](), default=lambda v: v.item()))
        print(k, json.dumps(res[k]), f"{time.time() - t:.0f} s", flush=True)
    left = [k for k in CHECKS if not (res.get(k, {}).get("ok") is True and res[k].get("ctrl") is True)]
    TF.put(f, res | {"when": TF.now(), "code_sha256": CODE, "ok": not left})
    print("gate", "PASS" if not left else f"not passed: {', '.join(left)}")
    return 0 if not left else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("look", "epochs", "facts", "gate")}
    p["look"].add_argument("--seed", type=int, choices=SEEDS, required=True)
    p["look"].add_argument("--log", default="/data/enric/logs/paper_c/tmft_sequence3.log")
    p["epochs"].add_argument("--expect-gpu", required=True)
    p["gate"].add_argument("--only", default="")
    a = ap.parse_args()
    return {"look": cmd_look, "epochs": cmd_epochs, "facts": cmd_facts, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
