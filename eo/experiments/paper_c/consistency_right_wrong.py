#!/usr/bin/env python
"""Paper C, cross-task consistency: when the three levels agree, are they right together or wrong together?

Reads stored class maps only (CPU, `.venv`). The rule was written before any number:
/data/enric/reports/paper_c/consistency/right_wrong/rule.md (its SHA-256 is recorded in every output).

Every labelled pixel is in one of six states, by its three written levels and the truth:
  0 RT      the levels follow the tree and L3 is right (so all three are)
  1 WT_L2   they follow the tree, L3 is wrong, L2 (and so L1) right
  2 WT_L1   they follow the tree, L3 and L2 wrong, L1 right
  3 WT_none they follow the tree, all three wrong
  4 I_ok    they break the tree, L3 right          5 I_bad   they break the tree, L3 wrong
G = (RT_path - RT_dir) / (agreement_path - agreement_dir); D = RT_path - RT_derive (derive: L1 and L2 from dir's L3).

    python consistency_right_wrong.py selftest               (gate RW2)
    python consistency_right_wrong.py model --model hfull42  (one model: its counts, gates RW1 and RW3)
    python consistency_right_wrong.py read                   (the verdicts and right_wrong.md)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[2], HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import consistency_step4 as S4  # noqa: E402
import consistency_step6_read as S6  # noqa: E402
import reben_paths as RB  # noqa: E402

BASE = Path("/data/enric/reports/paper_c/consistency")
OUT = BASE / "right_wrong"
K, LEVELS, NAMES, PATHS2 = 8, (1, 2, 3), ("dir", "chain", "rev"), ("chain", "rev")
READINGS, WEIGHTS, NST = ("one", "joint"), ("pixel", "class"), 6
#: tag -> (dataset, module, the module's model name, its report directory, its stored read)
MODELS = {"hfull42": ("MM-5B", S4, "hfull42", BASE / "step7", "read.json"),
          "hfull43": ("MM-5B", S4, "hfull43", BASE / "step7", "read.json"),
          "reben42": ("reBEN", RB, "s42", BASE / "reben/paths", "read.json"),
          "reben43": ("reBEN", RB, "s43", BASE / "reben/paths", "read.json"),
          "sprime42": ("MM-5B, S' (beside)", S6, "s5_42", BASE / "step6/read", "read_all.json"),
          "sprime43": ("MM-5B, S' (beside)", S6, "s5_43", BASE / "step6/read", "read_all.json")}
GROUPS = {"MM-5B": ("hfull42", "hfull43"), "reBEN": ("reben42", "reben43"), "MM-5B, S' (beside)": ("sprime42", "sprime43")}
SHIFT = {"chain": {1: 0, 2: 1, 3: 2}, "rev": {3: 0, 2: 1, 1: 2}}       # the cross pairing, by writing order


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def states(M, a, b, c, t1, t2, t3) -> np.ndarray:
    """The six states above, elementwise (M: the module that holds the tree)."""
    v, r3 = M.valid3(a, b, c), c == t3
    return np.where(v, np.where(r3, 0, np.where(b == t2, 1, np.where(a == t1, 2, 3))), np.where(r3, 4, 5)).astype(np.int64)


def tally(st: np.ndarray, t3: np.ndarray, n: int) -> np.ndarray:
    """states (..., M) and L3's truth (M,) -> (6, n) counts, summed over the leading axis."""
    code = st * n + (t3.astype(np.int64) - 1)
    return np.bincount(code.ravel(), minlength=NST * n).reshape(NST, n).astype(np.float64)


def count_model(M, draws: dict, truth: dict, scene: np.ndarray, S: int, progress: str = "") -> dict:
    """draws[name][lv] rows of (K, H, W); truth[lv] (N, H, W). Per-scene counts: C[(name, reading)] (S, 6, n), the
    same with another crop's truth (X), the joint vote's flows (S, 3, 3) and RW1's extra quantities."""
    n, N = M.NCLS[3], len(scene)
    sig = M.derangement(N, 0)
    keys = [(nm, r) for nm in NAMES + ("derive",) for r in READINGS]
    C, X = ({k: np.zeros((S, NST, n)) for k in keys} for _ in range(2))
    flow = {p: np.zeros((S, 3, 3)) for p in PATHS2}
    cross = {p: np.zeros((S, K)) for p in PATHS2}
    vone = {nm: np.zeros((S, K)) for nm in NAMES}
    lab_s, over, prev = np.zeros(S), np.zeros((S, 2)), None
    group = np.array([0, 1, 1, 1, 2, 2])
    t0 = time.time()
    for i in range(N):
        s, lab = scene[i], truth[3][i] > 0
        tt = {lv: np.asarray(truth[lv][i])[lab] for lv in LEVELS}
        both = lab & (truth[3][sig[i]] > 0)
        tx = {lv: np.asarray(truth[lv][sig[i]])[both] for lv in LEVELS}
        lab_s[s] += lab.sum()
        full = {nm: tuple(np.asarray(draws[nm][lv][i]) for lv in LEVELS) for nm in NAMES}
        one = dict(full)
        joint = {nm: M.joint_vote(*full[nm]) for nm in NAMES}
        d3, d3v = full["dir"][2], M.vote(full["dir"][2], n)
        one["derive"] = (M.P1[d3], M.P2[d3], d3)
        joint["derive"] = (M.P1[d3v], M.P2[d3v], d3v)
        js = {}
        for nm in NAMES + ("derive",):
            for r, w in (("one", one[nm]), ("joint", joint[nm])):
                st = states(M, *(x[..., lab] for x in w), tt[1], tt[2], tt[3])
                C[(nm, r)][s] += tally(st, tt[3], n) / (K if r == "one" else 1)
                X[(nm, r)][s] += (tally(states(M, *(x[..., both] for x in w), tx[1], tx[2], tx[3]), tx[3], n)
                                  / (K if r == "one" else 1))
                if r == "one" and nm in NAMES:
                    vone[nm][s] += (st < 4).sum(1)
                if r == "joint":
                    js[nm] = group[st]
        for p in PATHS2:
            flow[p][s] += np.bincount(js["dir"] * 3 + js[p], minlength=9).reshape(3, 3)
            q = {lv: (np.arange(K) + SHIFT[p][lv]) % K for lv in LEVELS}
            a, b, c = (x[:, lab] for x in full[p])
            cross[p][s] += M.valid3(a[q[1]], b[q[2]], c[q[3]]).sum(1)
        if prev is not None:                                     # RW1's control: dir's joint vote, one crop over
            pa, pb, pc = (x[lab] for x in prev)
            over[s] += [M.valid3(pa, pb, pc).sum(), ((pa == tt[1]) & (pb == tt[2]) & (pc == tt[3])).sum()]
        prev = joint["dir"]
        if progress and i % 400 == 399:
            print(f"{progress}: {i + 1}/{N}, {time.time() - t0:.0f} s", flush=True)
    return {"C": C, "X": X, "flow": flow, "cross": cross, "vone": vone, "lab": lab_s, "over": over}


def shares(C: np.ndarray, W: np.ndarray, weight: str) -> tuple:
    """(S, 6, n) counts -> the six shares (6,) and their replicates (B, 6)."""
    def f(x):                                                   # (..., 6, n)
        nc = x.sum(-2)
        if weight == "pixel":
            return x.sum(-1) / nc.sum(-1)[..., None]
        on = nc > 0
        return (x / np.where(on, nc, 1.0)[..., None, :]).sum(-1) / on.sum(-1)[..., None]
    return f(C.sum(0)), f(np.einsum("bs,sij->bij", W, C))


def stat(p, r) -> dict:
    return {"point": float(p), "ci": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]}


def word_G(st: dict) -> str:
    lo, hi = st["ci"]
    return "mostly right" if lo > 0.5 else "mostly wrong" if hi < 0.5 else "undecided"


def word_D(st: dict) -> str:
    lo, hi = st["ci"]
    return "more" if lo > 0 else "fewer" if hi < 0 else "level"


def analyse(C: dict, W: np.ndarray) -> dict:
    out = {}
    for w in WEIGHTS:
        for r in READINGS:
            sh = {nm: shares(C[(nm, r)], W, w) for nm in NAMES + ("derive",)}
            res = {}
            for nm, (p, q) in sh.items():
                ag, agr = p[:4].sum(), q[:, :4].sum(1)
                dis, disr = p[4:].sum(), q[:, 4:].sum(1)
                e = {"RT": stat(p[0], q[:, 0]), "WT": stat(p[1:4].sum(), q[:, 1:4].sum(1)), "I": stat(dis, disr),
                     "WT_split": [float(x) for x in p[1:4]], "I_L3_right": float(p[4]),
                     "right_when_agree": stat(p[0] / ag, q[:, 0] / agr)}
                if nm != "derive":
                    e["L3_right_when_disagree"] = stat(p[4] / dis, q[:, 4] / disr)
                if nm in PATHS2:
                    d, dr = sh["dir"]
                    gain, gainr = ag - d[:4].sum(), agr - dr[:, :4].sum(1)
                    e["gain"], e["gain_right"] = stat(gain, gainr), stat(p[0] - d[0], q[:, 0] - dr[:, 0])
                    e["G"] = stat((p[0] - d[0]) / gain, (q[:, 0] - dr[:, 0]) / gainr)
                    e["G"]["word"] = word_G(e["G"])
                    o, or_ = sh["derive"]
                    e["D"] = stat(p[0] - o[0], q[:, 0] - or_[:, 0])
                    e["D"]["word"] = word_D(e["D"])
                res[nm] = e
            out[f"{w}/{r}"] = res
    return out


def load(tag: str) -> tuple:
    ds, M, name, base, _ = MODELS[tag]
    views = M.test_views()
    pos = M.positions(False, views)
    scene, names = M.scene_index(views, pos)
    truth = {lv: np.load(base / "labels" / f"truth_L{lv}.npy", mmap_mode="r") for lv in LEVELS}
    md = base / "maps" / name
    m = {p: {lv: np.load(md / f"{p}_L{lv}.npy", mmap_mode="r") for lv in lvs}
         for p, lvs in (("dir1", (1,)), ("dir2", (2,)), ("dir3", (3,)), ("chain", LEVELS), ("rev", LEVELS))}
    draws = {"dir": {lv: m[f"dir{lv}"][lv] for lv in LEVELS}, "chain": m["chain"], "rev": m["rev"]}
    if not all(len(draws[p][lv]) == len(pos) == len(truth[lv]) for p in NAMES for lv in LEVELS):
        raise SystemExit(f"{tag}: the maps, the truth and the views differ in length")
    return M, draws, truth, scene, len(names)


def cmd_model(a) -> int:
    ds, _, name, base, rd = MODELS[a.model]
    M, draws, truth, scene, S = load(a.model)
    W = M.boot_weights(S)
    t0 = time.time()
    c = count_model(M, draws, truth, scene, S, a.model)
    old = json.loads((base / rd).read_text())["models"][name]
    diffs = {}
    for nm in NAMES:
        for key, num, st in (("one v", c["vone"][nm], old[nm]["one_sample"]["v"]),
                             ("joint v", c["C"][(nm, "joint")][:, :4].sum((1, 2)), old[nm]["joint_vote"]["v"]),
                             ("joint full path", c["C"][(nm, "joint")][:, 0].sum(1), old[nm]["joint_vote"]["full_path_acc"])):
            p, r = M.rate(num, c["lab"], W)
            diffs[f"{nm} {key}"] = max(abs(p - st["point"]), *(abs(x - y) for x, y in zip(M.interval(r), st["ci"])))
        if nm in PATHS2:
            p, r = M.rate(c["cross"][nm], c["lab"], W)
            st = old[nm]["cross_one_sample"]["v"]
            diffs[f"{nm} cross v"] = max(abs(p - st["point"]), *(abs(x - y) for x, y in zip(M.interval(r), st["ci"])))
    ov = c["over"].sum(0) / c["lab"].sum()
    ctl = max(abs(ov[0] - old["dir"]["joint_vote"]["v"]["point"]), abs(ov[1] - old["dir"]["joint_vote"]["full_path_acc"]["point"]))
    rw1 = {"max_diff": max(diffs.values()), "diffs": diffs, "control_one_crop_over": float(ctl),
           "ok": bool(max(diffs.values()) <= 1e-9 and ctl > 1e-3)}
    x = analyse(c["X"], W)
    wx = {f"{k_} {p}": x[k_][p]["G"] for k_ in x for p in PATHS2}
    rw3 = {"G_other_crop": wx, "ok": all(v["word"] != "mostly right" for v in wx.values())}
    fl = {p: {"rows dir, columns path (RT, WT, I)": (c["flow"][p].sum(0) / c["lab"].sum()).tolist()} for p in PATHS2}
    res = {"model": a.model, "dataset": ds, "when": S4.now(), "code_sha256": sha(__file__), "rule_sha256": sha(OUT / "rule.md"),
           "stored_read": str(base / rd), "scenes": S, "crops": len(scene), "labelled_pixels": float(c["lab"].sum()),
           "RW1": rw1, "RW3": rw3, "read": analyse(c["C"], W), "flow_joint": fl, "seconds": time.time() - t0}
    S4.dump(OUT / f"{a.model}.json", res)
    np.savez(OUT / f"{a.model}_counts.npz", lab=c["lab"], **{f"{k_[0]}_{k_[1]}": v for k_, v in c["C"].items()})
    print(f"{a.model}: RW1 {rw1['ok']} (max {rw1['max_diff']:.2e}, control {ctl:.3f}); RW3 {rw3['ok']}; {res['seconds']:.0f} s", flush=True)
    return 0 if rw1["ok"] and rw3["ok"] else 1


def cmd_selftest(a) -> int:
    rng, checks = np.random.default_rng(0), {}
    for label, M in (("MM-5B", S4), ("reBEN", RB)):
        n1, n2, n = M.NCLS[1], M.NCLS[2], M.NCLS[3]
        N, H, S = 12, 6, 3
        scene = np.arange(N) % S
        t3 = rng.integers(0, n + 1, (N, H, H)).astype(np.uint8)
        truth = {1: M.P1[t3], 2: M.P2[t3], 3: t3}
        W = M.boot_weights(S, 200)

        def rnd(p):                                              # noisy draws: the truth, else a random class
            out = {}
            for lv, q in ((1, n1), (2, n2), (3, n)):
                z = rng.integers(1, q + 1, (N, K, H, H)).astype(np.uint8)
                keep = rng.random(z.shape) < p
                out[lv] = np.where(keep & (truth[lv][:, None] > 0), truth[lv][:, None], z).astype(np.uint8)
            return out
        d = rnd(0.7)
        draws = {"dir": d, "chain": rnd(0.6), "rev": rnd(0.5)}
        c = count_model(M, draws, truth, scene, S)
        slow = np.zeros((S, NST, n))
        for i in range(N):
            for y in range(H):
                for x in range(H):
                    t = int(t3[i, y, x])
                    if t == 0:
                        continue
                    for k in range(K):
                        u, v, w = (int(draws["chain"][lv][i, k, y, x]) for lv in LEVELS)
                        if int(M.P2[w]) == v and int(M.P1[w]) == u:
                            q = 0 if w == t else 1 if v == int(M.P2[t]) else 2 if u == int(M.P1[t]) else 3
                        else:
                            q = 4 if w == t else 5
                        slow[scene[i], q, t - 1] += 1 / K
        checks[f"{label}: counts equal a per-pixel loop"] = bool(np.allclose(slow, c["C"][("chain", "one")], atol=1e-9))
        checks[f"{label}: shares sum to 1"] = all(abs(shares(v, W, w)[0].sum() - 1) < 1e-12 for v in c["C"].values() for w in WEIGHTS)
        # planted repairs of dir's disagreements: to the truth, and to a wrong triple that follows the tree
        bad = ~M.valid3(d[1], d[2], d[3])
        T3 = np.broadcast_to(t3[:, None], bad.shape)
        wrong = (np.where(T3 == 0, 1, T3) % n + 1).astype(np.uint8)
        for word, tgt, g in (("mostly right", T3, 1.0), ("mostly wrong", wrong, 0.0)):
            f3 = np.where(bad, tgt, d[3]).astype(np.uint8)
            pl = {1: np.where(bad, M.P1[tgt], d[1]).astype(np.uint8), 2: np.where(bad, M.P2[tgt], d[2]).astype(np.uint8), 3: f3}
            r = analyse(count_model(M, {"dir": d, "chain": pl, "rev": pl}, truth, scene, S)["C"], W)["pixel/one"]["chain"]["G"]
            checks[f"{label}: planted {word}"] = bool(abs(r["point"] - g) < 1e-12 and r["word"] == word)
    ok = all(checks.values())
    S4.dump(OUT / "RW2.json", {"ok": ok, "checks": checks, "code_sha256": sha(__file__), "when": S4.now()})
    for k_, v in checks.items():
        print("PASS" if v else "FAIL", k_)
    return 0 if ok else 1


def same(words: list, mixed: str = "mixed") -> str:
    return words[0] if len(set(words)) == 1 else f"{mixed} ({', '.join(words)})"


def cmd_read(a) -> int:
    code, g = sha(__file__), json.loads((OUT / "RW2.json").read_text())
    if not g["ok"] or g["code_sha256"] != code:
        raise SystemExit("RW2 has not passed on this file")
    M = {t: json.loads((OUT / f"{t}.json").read_text()) for t in MODELS if (OUT / f"{t}.json").exists()}
    for t, m in M.items():
        if m["code_sha256"] != code or not (m["RW1"]["ok"] and m["RW3"]["ok"]):
            raise SystemExit(f"{t}: another version of this file, or a gate failed")
    pc = lambda s: f"{100 * s['point']:.1f} [{100 * s['ci'][0]:.1f}, {100 * s['ci'][1]:.1f}]"  # noqa: E731
    L = ["# Right together or wrong together?", "", f"code {code[:12]}, rule {sha(OUT / 'rule.md')[:12]}, {S4.now()}. Percent, with 95% intervals.", ""]
    verdicts = {}
    for ds, tags in GROUPS.items():
        if not all(t in M for t in tags):
            L += [f"## {ds}: not all models read", ""]
            continue
        L += [f"## {ds}", ""]
        for p in PATHS2:
            for w in WEIGHTS:
                e = [M[t]["read"][f"{w}/{r}"][p] for r in READINGS for t in tags]
                verdicts[f"{ds} | {p} | {w}"] = {"G": same([x["G"]["word"] for x in e]), "D": same([x["D"]["word"] for x in e])}
                L.append(f"- **{p}, by {w}:** the gained agreement is {verdicts[f'{ds} | {p} | {w}']['G']}; right pixels against the tree's free agreement: {verdicts[f'{ds} | {p} | {w}']['D']}.")
        for w in WEIGHTS:
            for r in READINGS:
                L += ["", f"### by {w}, {'one sample' if r == 'one' else 'joint vote'}", "",
                      "| model | way | right together | wrong together | disagree | right when agreeing | L3 right when disagreeing | gain that is right (G) | D, points |", "|---|---|---|---|---|---|---|---|---|"]
                for t in tags:
                    for nm in NAMES + ("derive",):
                        x = M[t]["read"][f"{w}/{r}"][nm]
                        L.append(f"| {t} | {nm} | {pc(x['RT'])} | {pc(x['WT'])} | {pc(x['I'])} | {pc(x['right_when_agree'])} | "
                                 f"{pc(x['L3_right_when_disagree']) if 'L3_right_when_disagree' in x else '-'} | "
                                 f"{pc(x['G']) if 'G' in x else '-'} | {pc(x['D']) if 'D' in x else '-'} |")
        L.append("")
    S4.dump(OUT / "read.json", {"when": S4.now(), "code_sha256": code, "rule_sha256": sha(OUT / "rule.md"), "verdicts": verdicts})
    (OUT / "right_wrong.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("selftest", "model", "read"))
    ap.add_argument("--model", choices=tuple(MODELS))
    a = ap.parse_args()
    return {"selftest": cmd_selftest, "model": cmd_model, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
