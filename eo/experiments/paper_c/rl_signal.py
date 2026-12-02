#!/usr/bin/env python
"""Paper C step 1, S1: does RL on the metric have anything to learn from? (docs/plans/paper_c_step1.md, S1; CPU)

Every stored sample of a current model on val gets the first-order reward of the benchmark's metric: the change in the
dataset's macro F1 (BEN v2) or mIoU (PASTIS-7) if this input's answer were this sample, with the counts taken at the
reference decisions (the vote over all the input's stored samples). Then the step plan's measures, fixed before the
numbers: m1 (one sample per input), b8 (each input's best of 8 by the reward, an oracle that reads the truth; on 64
samples the mean over 8 disjoint groups), b64, v8 and v64 (the vote over the same samples), the spread of the reward
within an input, and the class groups. And its gates, each with a control that must fire. Metric values are points.

    # BEN v2 (`.venv`): a `steps` npz of eo/experiments/bigearthnet/benv2_opt_decode.py (every sample's labels kept)
    python eo/experiments/paper_c/rl_signal.py ben --steps <...>/steps/S2.npz --name o4b_s42_S2 --out <json> \\
        [--stored <the same save's stored views npz>]           # G3: the new decode against the stored one
    python eo/experiments/paper_c/rl_signal.py ben-g1 --stored <views npz> --out <json>   # G1 on a stored read
    # PASTIS-7 (`a2seg`): every sample's native class map (step70e_votes.py decode) and its generation (G1, G2)
    python eo/experiments/paper_c/rl_signal.py seg --classmaps <votes dir> --name j196_s42 --out <json> \\
        [--gen <gen dir with score.json, k1/, k1b/>] [--ref-read <read.json>:<dotted key of the K-vote mIoU, points>]
    # the rule over the runs' JSONs
    python eo/experiments/paper_c/rl_signal.py read --dir <dir of the JSONs> --spec <spec.json> --out <read.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

BAR = 1.0                          # metric points: the step plan's bar
PERM_SEED = 20261202               # the controls' derangements
BEN_PRIOR = Path("/data/enric/reports/benv2/opt/class_prior.json")   # A4's train class frequencies
FAVOUR = {"A": 3, "B": 2, "C": 1, "D": 0}


def derange(n: int, seed: int = PERM_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if n < 2 or not (p == np.arange(n)).any():
            return p


def groups_of(K: int):
    if K == 8:
        return [np.arange(8)]
    if K % 8 or K < 16:
        raise ValueError(f"K = {K}: the step plan reads K = 8, or disjoint groups of 8")
    return [np.arange(8 * g, 8 * g + 8) for g in range(K // 8)]


def spread(R: np.ndarray, groups) -> dict:
    """R (N, K): the share of inputs whose 8 rewards are all equal (RLOO's update is zero there), and the mean
    within-input SD over the SD of the input means, each averaged over the groups."""
    zero, ratio = [], []
    for g in groups:
        r = R[:, g]
        zero.append(float((np.abs(r - r[:, :1]) <= 1e-12).all(1).mean()))
        between = float(r.mean(1).std())
        ratio.append(float(r.std(1).mean() / between) if between > 0 else float("nan"))
    return {"zero_signal_share": float(np.mean(zero)), "within_over_between_sd": float(np.mean(ratio))}


def outcome(m: dict) -> str:
    """The step plan's rule on one set of measures (macro values, points). B or C needs b64 and v64."""
    if m["b8"] - m["m1"] < BAR:
        return "D"
    if m["b8"] >= m["v8"] + BAR:
        return "A"
    if m.get("b64") is None:
        return "B|C"
    return "B" if m["b64"] >= m["v64"] + BAR else "C"


def check(name: str, ok: bool, detail: str, control_fired: bool | None = None) -> dict:
    status = "PASS" if ok and control_fired is not False else "FAIL"
    return {"check": name, "status": status, "detail": detail, "control_fired": control_fired}


# ============================================================================== BEN v2
N_CLS = 19


def ben_sets(emitted: np.ndarray) -> np.ndarray:
    """emitted (N, K, S) int8 (class index per step, 19 = EO_BEN, -1 once stopped) -> sets (N, K, 19) bool."""
    e = emitted.astype(np.int64)
    N, K, S = e.shape
    sets = np.zeros((N, K, N_CLS), bool)
    for s in range(S):
        c = e[:, :, s]
        n, k = np.nonzero((c >= 0) & (c < N_CLS))
        sets[n, k, c[n, k]] = True
    return sets


def ben_f1(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """GEO-Bench-2's per-class F1 (eo/eval/ben.f1_macro_tm: zero where 0/0, all 19 in the mean), in points."""
    from eo.eval import ben as E
    return 100 * np.asarray(E.f1_macro_tm(truth, pred)["per_class_f1"], dtype=np.float64)


def ben_weights(truth: np.ndarray, ref: np.ndarray):
    """Per class, the first-order change in macro F1 of one more hit and of one more false alarm, at `ref`'s counts:
    F1_c = 2TP / D with D = 2TP + FP + FN; a hit adds (2 - F1_c) / D, a false alarm takes F1_c / D; over 19 classes."""
    tp = (truth & ref).sum(0).astype(np.float64)
    fp = (~truth & ref).sum(0).astype(np.float64)
    fn = (truth & ~ref).sum(0).astype(np.float64)
    D = 2 * tp + fp + fn
    safe = np.where(D > 0, D, 1.0)
    F = np.where(D > 0, 2 * tp / safe, 0.0)
    return np.where(D > 0, (2 - F) / safe, 0.0) / N_CLS, np.where(D > 0, F / safe, 0.0) / N_CLS


def ben_reward(sets: np.ndarray, truth: np.ndarray, hit: np.ndarray, fa: np.ndarray) -> np.ndarray:
    t = truth[:, None, :]
    return 100 * (((sets & t) * hit).sum(-1) - ((sets & ~t) * fa).sum(-1))


def ben_rare() -> np.ndarray:
    """BEN's 6 rarest classes by A4's train frequencies (class_prior.json), as indices into the 19."""
    d = json.loads(BEN_PRIOR.read_text())
    f = np.asarray(d["f"], dtype=np.float64)
    if f.shape != (N_CLS,):
        raise ValueError(f"{BEN_PRIOR}: 'f' has shape {f.shape}, not ({N_CLS},)")
    return np.sort(np.argsort(f, kind="stable")[:6])


def ben_measures(sets: np.ndarray, truth: np.ndarray, rare: np.ndarray):
    N, K, _ = sets.shape
    groups = groups_of(K)
    hit, fa = ben_weights(truth, sets.mean(1) > 0.5)
    R = ben_reward(sets, truth, hit, fa)
    ar = np.arange(N)
    other = np.setdiff1d(np.arange(N_CLS), rare)

    def summ(per):
        return {"macro": float(per.mean()), "rare6": float(per[rare].mean()), "other13": float(per[other].mean())}

    names = json.loads(BEN_PRIOR.read_text())["classes"]
    out = {"K": int(K), "n": int(N), "rare_classes": rare.tolist(), "rare_names": [names[c] for c in rare],
           "m1": summ(np.mean([ben_f1(truth, sets[:, k]) for k in range(K)], 0)),
           "b8": summ(np.mean([ben_f1(truth, sets[ar, g[R[:, g].argmax(1)]]) for g in groups], 0)),
           "v8": summ(np.mean([ben_f1(truth, sets[:, g].mean(1) > 0.5) for g in groups], 0))}
    if K >= 64:
        out["b64"] = summ(ben_f1(truth, sets[ar, R.argmax(1)]))
        out["v64"] = summ(ben_f1(truth, sets.mean(1) > 0.5))
    out["spread"] = spread(R, groups)
    out["outcome"] = outcome({k: out[k]["macro"] for k in ("m1", "b8", "v8", "b64", "v64") if k in out})
    return out, R


def ben_g0(z) -> dict:
    """The parse: the sets' sample frequency equals the npz's own sample_freq. Control: classes shifted by one."""
    sets = ben_sets(z["emitted"])
    d = float(np.abs(sets.mean(1) - z["sample_freq"]).max())
    e = z["emitted"].astype(np.int64)
    shifted = np.where((e >= 0) & (e < N_CLS), (e + 1) % N_CLS, e)
    dc = float(np.abs(ben_sets(shifted).mean(1) - z["sample_freq"]).max())
    return check("G0 the sets parse to the stored sample frequencies", d <= 1e-6,
                 f"max |freq - sample_freq| {d:.3g}; control (classes shifted) {dc:.3g}", dc > 1e-3)


def ben_g1(stored: Path) -> dict:
    """G1: macro F1 at 0.5 of a decode's stored marginal equals the decode's own stored read (a fraction, to 1e-9).
    Control: the truth deranged over inputs misses it by more than 1 point."""
    from eo.eval import ben as E
    z = np.load(stored)
    want = json.loads(stored.with_suffix(".json").read_text())["marginal_macro_f1_at_0.5"]
    got = E.f1_macro_tm(z["truth"], z["marginal"] > 0.5)["macro_f1"]
    ctl = E.f1_macro_tm(z["truth"][derange(len(z["truth"]))], z["marginal"] > 0.5)["macro_f1"]
    where = "/".join(stored.parts[-4:])
    return check(f"G1 BEN macro F1 reproduces {where}", abs(got - want) <= 1e-9,
                 f"stored {want:.12f}, here {got:.12f}; control (truth deranged) {ctl:.4f}", abs(ctl - want) >= 0.01)


def ben_g3(new, stored: Path) -> dict:
    """G3: the new decode's per-class sample frequencies against the stored decode of the same save, per patch:
    mean |difference| at most a quarter of the same with the stored patches deranged."""
    s = np.load(stored)
    if not np.array_equal(new["rows"], s["rows"]):
        return check("G3 the new decode against the stored one", False, "rows differ")
    from eo.eval import ben as E
    if not np.array_equal(new["truth"], s["truth"]):
        return check("G3 the new decode against the stored one", False, "truth differs")
    a, b = new["sample_freq"].astype(np.float64), s["sample_freq"].astype(np.float64)
    d = float(np.abs(a - b).mean())
    dc = float(np.abs(a - b[derange(len(b))]).mean())
    mf = {k: float(100 * E.f1_macro_tm(new["truth"], x > 0.5)["macro_f1"])
          for k, x in (("new_marginal", new["marginal"]), ("stored_marginal", s["marginal"]))}
    return check("G3 the new decode against the stored one", d <= 0.25 * dc,
                 f"mean |freq difference| {d:.5f} against {dc:.5f} deranged (ratio {d / dc:.3f}); macro F1 at 0.5 of "
                 f"the marginal: new {mf['new_marginal']:.3f}, stored {mf['stored_marginal']:.3f}", dc > 0)


def cmd_ben(a) -> int:
    z = np.load(a.steps)
    gates = [ben_g0(z), ben_g1(Path(a.steps))]
    if a.stored:
        gates += [ben_g1(Path(a.stored)), ben_g3(z, Path(a.stored))]
    sets, truth = ben_sets(z["emitted"]), z["truth"].astype(bool)
    res, R = ben_measures(sets, truth, ben_rare())
    res.update(name=a.name, task="benv2", steps=str(a.steps), gates=gates,
               gates_pass=all(g["status"] == "PASS" for g in gates))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    np.savez_compressed(Path(a.out).with_suffix(".rewards.npz"), R=R.astype(np.float32), rows=z["rows"])
    print(json.dumps({k: res[k] for k in ("name", "outcome", "gates_pass")}), flush=True)
    return 0 if res["gates_pass"] else 1


def cmd_ben_g1(a) -> int:
    g = ben_g1(Path(a.stored))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(g, indent=1) + "\n")
    print(json.dumps(g), flush=True)
    return 0 if g["status"] == "PASS" else 1


# ============================================================================== PASTIS-7
def seg_task():
    from eo.maps import palette as P
    t = P.TASKS["pastis"]
    return int(t.n_classes), t.ignore


def seg_truth(votes: Path):
    import pandas as pd
    from eo.eval import seg as SEG
    v = json.loads((votes / "views.json").read_text())
    df = pd.DataFrame({"view": v["view"], "sample_id": v["sample_id"], "split": "val"})
    return SEG.gt_for_views("pastis", df)


def seg_cm(maps_v: np.ndarray, gt: np.ndarray, C: int, ignore) -> np.ndarray:
    """One view: maps (K, H, W) against gt (H, W) -> (K, C, C) confusion over the valid pixels (Confusion.update's)."""
    g = gt.astype(np.int64).ravel()
    valid = g != ignore if ignore is not None else np.ones_like(g, bool)
    m = maps_v.reshape(maps_v.shape[0], -1)[:, valid].astype(np.int64)
    return np.stack([np.bincount(g[valid] * C + m[k], minlength=C * C).reshape(C, C) for k in range(len(m))])


def counts_of(cm: np.ndarray) -> np.ndarray:
    """(..., C, C) confusion -> (..., C, 3): tp, fp, fn."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    return np.stack([tp, cm.sum(-2) - tp, cm.sum(-1) - tp], -1)


def miou(counts: np.ndarray, ignore):
    """counts (V, C, 3) -> eo/maps/scoring.Confusion.result's mIoU (points), per-class IoU (points), scored mask."""
    tp, fp, fn = (counts.sum(0)[:, i].astype(np.float64) for i in range(3))
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.where(denom > 0, denom, 1), 0.0)
    w = np.ones(len(tp))
    if ignore is not None:
        w[ignore] = 0
    w[(2 * tp + fp + fn) == 0] = 0
    return 100 * float((w * iou).sum() / w.sum()), 100 * iou, w > 0


def vote(maps_v: np.ndarray, C: int) -> np.ndarray:
    """eo/eval/seg.vote: per pixel the class most samples wrote, ties to the lower class. (K, H, W) -> (H, W)."""
    return np.stack([(maps_v == c).sum(0) for c in range(C)]).argmax(0)


def seg_weights(ref: np.ndarray, ignore):
    """Per class, the first-order change in mIoU of one more right pixel and of one more wrong one, at `ref`'s counts
    (V, C, 3): IoU_c = TP / U with U = TP + FP + FN; a right pixel adds 1 / U, a wrong one takes IoU_c / U; over the
    scored classes."""
    tp, fp, fn = (ref.sum(0)[:, i].astype(np.float64) for i in range(3))
    U = tp + fp + fn
    _, _, scored = miou(ref, ignore)
    ok = scored & (U > 0)
    safe = np.where(U > 0, U, 1.0)
    iou = np.where(U > 0, tp / safe, 0.0)
    n = ok.sum()
    return np.where(ok, 1 / safe, 0.0) / n, np.where(ok, iou / safe, 0.0) / n


def cmd_seg(a) -> int:
    C, ignore = seg_task()
    votes = Path(a.classmaps)
    maps = np.load(votes / "classmaps.npy", mmap_mode="r")
    labels, s_idx = seg_truth(votes)
    V, K = maps.shape[:2]
    if len(s_idx) != V:
        raise SystemExit(f"{V} views of class maps, {len(s_idx)} in views.json")
    groups = groups_of(K)
    cm = np.zeros((V, K, C, C), np.int64)
    vcounts = np.zeros((len(groups) + 1, V, C, 3), np.int64)       # each group's vote, then all K's
    for v in range(V):
        mv = np.asarray(maps[v])
        if ignore is not None and (mv == ignore).any():
            raise SystemExit(f"view {v}: a sample predicts the ignored class {ignore}, which the scorer refuses")
        if mv.max() >= C:
            raise SystemExit(f"view {v}: class {int(mv.max())} >= {C}")
        gt = labels[s_idx[v]]
        cm[v] = seg_cm(mv, gt, C, ignore)
        vm = np.stack([vote(mv[g], C) for g in groups] + [vote(mv, C)])
        vcounts[:, v] = counts_of(seg_cm(vm, gt, C, ignore))
    counts = counts_of(cm)                                          # (V, K, C, 3)
    hit, fa = seg_weights(vcounts[-1], ignore)                      # reference: the vote over all K
    R = 100 * ((counts[..., 0] * hit).sum(-1) - (counts[..., 1] * fa).sum(-1))
    ar = np.arange(V)
    true_px = counts[:, 0, :, 0].sum(0) + counts[:, 0, :, 2].sum(0)   # tp + fn of any sample: the true pixels
    _, _, scored = miou(vcounts[-1], ignore)
    order = [c for c in np.argsort(true_px, kind="stable") if scored[c]]
    n_s = len(order)
    cls_groups = {"rarest7": order[:7], "middle": order[7:n_s - 5], "top5": order[n_s - 5:]}

    def summ(per_list):
        m = [miou(x, ignore) for x in per_list]
        per = np.mean([x[1] for x in m], 0)
        out = {"macro": float(np.mean([x[0] for x in m]))}
        out.update({k: float(per[v].mean()) for k, v in cls_groups.items()})
        return out

    res = {"K": int(K), "n": int(V), "class_groups": {k: [int(c) for c in v] for k, v in cls_groups.items()},
           "m1": summ([counts[:, k] for k in range(K)]),
           "b8": summ([counts[ar, g[R[:, g].argmax(1)]] for g in groups]),
           "v8": summ([vcounts[i] for i in range(len(groups))])}
    if K >= 64:
        res["b64"] = summ([counts[ar, R.argmax(1)]])
        res["v64"] = summ([vcounts[-1]])
    res["spread"] = spread(R, groups)
    res["outcome"] = outcome({k: res[k]["macro"] for k in ("m1", "b8", "v8", "b64", "v64") if k in res})

    gates = []
    refs = []                                   # (what, stored mIoU in points, tolerance in points)
    if a.gen and (Path(a.gen) / "score.json").exists():
        refs.append((f"{Path(a.gen).parent.name}/{Path(a.gen).name}/score.json (a fraction, to 1e-9)",
                     100 * json.loads((Path(a.gen) / "score.json").read_text())["result"]["mIoU"], 1e-7))
    if a.ref_read:
        path, key = a.ref_read.rsplit(":", 1)
        x = json.loads(Path(path).read_text())
        for part in key.split("."):
            x = x[part]
        refs.append((f"{path}:{key} (points, to 1e-9)", float(x), 1e-9))
    if refs:
        got = miou(vcounts[-1], ignore)[0]
        perm = derange(V)
        ctl_counts = np.stack([counts_of(seg_cm(vote(np.asarray(maps[v]), C)[None], labels[s_idx[perm[v]]], C,
                                                ignore))[0] for v in range(V)])
        ctl = miou(ctl_counts, ignore)[0]
        for what, want, tol in refs:
            gates.append(check(f"G1 the {K}-sample vote's mIoU reproduces {what}", abs(got - want) <= tol,
                               f"stored {want:.10f}, here {got:.10f}; control (truth deranged) {ctl:.4f}",
                               abs(ctl - want) >= 1.0))
    if a.gen:
        gen = Path(a.gen)
        for sub in ("k1", "k1b"):
            p = gen / sub / "per_patch_cm.npy"
            if not p.exists():
                continue
            note = json.loads((gen / sub / "score.json").read_text())["source"].get("note", "")
            j = int(note.split()[1]) if note.startswith("sample ") else (0 if sub == "k1" else None)
            if j is None:
                continue
            st = np.load(p)
            other = 1 - j if K > 1 else None
            same = bool(np.array_equal(cm[:, j], st))
            ctl = None if other is None else not np.array_equal(cm[:, other], st)
            gates.append(check(f"G2 sample {j} scored alone equals {sub}/per_patch_cm.npy", same,
                               f"exact: {same}; control (sample {other} against it) differs: {ctl}", ctl))
    res.update(name=a.name, task="pastis7", classmaps=str(votes), gates=gates,
               gates_pass=all(g["status"] == "PASS" for g in gates))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    np.savez_compressed(Path(a.out).with_suffix(".rewards.npz"), R=R.astype(np.float32))
    print(json.dumps({k: res[k] for k in ("name", "outcome", "gates_pass")}), flush=True)
    return 0 if res["gates_pass"] else 1


# ============================================================================== the rule over the runs
def cmd_read(a) -> int:
    runs = {p.stem: json.loads(p.read_text()) for p in sorted(Path(a.dir).glob("*.json"))
            if p.name not in ("read.json",) and not p.name.startswith("g1_")}
    spec = json.loads(Path(a.spec).read_text())
    out = {"runs": {}, "tasks": {}}
    for name, r in runs.items():
        flat = {k: r[k]["macro"] for k in ("m1", "b8", "v8", "b64", "v64") if k in r}
        out["runs"][name] = {"measures": flat, "b8_minus_m1": flat["b8"] - flat["m1"],
                             "b8_minus_v8": flat["b8"] - flat["v8"],
                             "b64_minus_v64": (flat["b64"] - flat["v64"]) if "b64" in flat else None,
                             "outcome": r["outcome"], "gates_pass": r["gates_pass"], "spread": r["spread"]}
    for task, s in spec.items():
        rows = []
        for row in s["primary_rows"]:                    # each row: the runs averaged (seeds of one model)
            ms = [out["runs"][n]["measures"] for n in row["runs"]]
            m = {k: float(np.mean([x[k] for x in ms])) for k in ("m1", "b8", "v8")}
            k64 = out["runs"][row["k64"]]["measures"]
            m.update(b64=k64["b64"], v64=k64["v64"])
            rows.append({"row": row["row"], "measures": m, "outcome": outcome(m)})
        worst = min(rows, key=lambda x: FAVOUR[x["outcome"]])
        out["tasks"][task] = {"rows": rows, "outcome": worst["outcome"], "second_models": {
            n: out["runs"][n]["outcome"] for n in s.get("second", [])}}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({t: v["outcome"] for t, v in out["tasks"].items()}), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("ben")
    b.add_argument("--steps", required=True)
    b.add_argument("--name", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--stored", default=None)
    g = sub.add_parser("ben-g1")
    g.add_argument("--stored", required=True)
    g.add_argument("--out", required=True)
    s = sub.add_parser("seg")
    s.add_argument("--classmaps", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--gen", default=None)
    s.add_argument("--ref-read", default=None)
    r = sub.add_parser("read")
    r.add_argument("--dir", required=True)
    r.add_argument("--spec", required=True)
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    return {"ben": cmd_ben, "ben-g1": cmd_ben_g1, "seg": cmd_seg, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
