#!/usr/bin/env python
"""Paper C Thread 1, C1.5's α refit: the read (docs/plans/paper_c_thread1.md, C1.5, "The α refit"; `a2seg` env, CPU).

    python eo/experiments/paper_c/c15_alpha.py read [--votes DIR] [--out DIR] [--job-script FILE]
    python eo/experiments/paper_c/c15_alpha.py check [--out DIR]

read   S's and M1''s val vote counts (c15_votes.py counts on the kit's val decodes) -> each task's α, by the plan's rule
       (written 13 Dec, before any of these decodes existed):
         - the measure is T1's headline: PASTIS-7 the stack (TTA-64 corrected), CloudSen12 K40 corrected, KuroSiwo K40
           corrected. The vote is A2's Test 2: w_c = f_c^(-α) on T1's fixed class priors, a pixel takes argmax_c w_c V_c,
           ties to the lower class (t1_test_read.cms_of, whose functions this calls);
         - the val samples fall in two fixed halves, as A2 split them: PASTIS-7's 482 patches by sorted patch id,
           alternating (step70e_read.halves); CloudSen12's 535 tiles and KuroSiwo's 1,000 samples by A2's files;
         - on each half, for each α in {0, 0.25, 0.5, 0.75, 1}: each model's mIoU (the confusion summed over the half;
           PASTIS ignores void), then the mean over the 10 models (S and M1', seeds 42-46). The half's α is the best
           mean, ties to the lower α;
         - the halves agree: that α, for both rows. They differ: the best mean over the whole val, ties to the lower α;
         - α = 1 (the grid's end) is kept and flagged; the grid is not extended.
       Beside, not ruled: each row's own choice over its five models, each model's, the whole val's curve, T1's α.
       Every count must be one of the kit's val decodes (the checkpoint its job script names, split val, validity 4
       passed), all counted on one kind of card. No test label or test decode is read.
check  The path against known answers, each with a control:
         C1 T1's four models' stored val counts read at T1's α reproduce T1's val references within 1e-6 (as T1's
            check); control: the labels one sample off read more than 10 points lower;
         C2 A2 step 7.0e's frequency-corrected TTA-64 (p7etta): the whole val's mIoU at each α within 1e-6 of its read,
            and each half's α (0.5 and 0.5) reproduced; control: the halves swapped for a seeded random split change
            a half's curve;
         C3 the halves: A2's two files by SHA-256 (535 tiles 268 / 267, 1,000 samples 500 / 500); PASTIS-7's 482 val
            patches 241 / 241 and equal to step70e_read.halves;
         C4 the rule on made-up curves: agreement, disagreement (the whole val decides), ties (the lower α), the edge
            flagged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SEGX = REPO / "eo/experiments/segmentation"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SEGX))
import t1_test_read as T1                     # noqa: E402

A2 = Path("/data/enric/reports/a2_seg")
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
TASKS = ("pastis", "cloudsen12", "kurosiwo")
GRP = {"pastis": "p7", "cloudsen12": "c12", "kurosiwo": "ks"}
SRC = {"pastis": "counts_tta64.npy", "cloudsen12": "counts_k40.npy", "kurosiwo": "counts_k40.npy"}
HALVES = {"cloudsen12": (A2 / "step70i/halves_cloudsen12.json",
                         "cd2b3b747bc7595410387391e1395da05d7911e065e96f944fdb28627ecbeac6"),
          "kurosiwo": (A2 / "umt/g2/halves_kurosiwo.json",
                       "6c8c84e57e53010c06887c8f37543c2f1c855e5f1ad6970bf09470e78c9886ba")}
N_SAMPLES = {"pastis": 482, "cloudsen12": 535, "kurosiwo": 1000}
VOTES = Path("/data/enric/reports/paper_c/thread1/c15v/votes")
OUT = Path("/data/enric/reports/paper_c/thread1/c15v/alpha")
JOB = Path("/data/enric/rcp_n6/c15v/jobs/t1v_dec.sh")
PL = "/mnt/lts4-students/scratch/students/guasch/mor-eo-rcp/runs/pretrain"
ROWS = ("s", "m")
SEEDS = (42, 43, 44, 45, 46)


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ the rule (pure)
def halves_pastis(sample_ids) -> np.ndarray:
    """0 / 1 per patch: sorted patch id, alternating (step70e_read.halves, A2 Test 2's split)."""
    order = np.argsort(np.asarray([int(s) for s in sample_ids]), kind="stable")
    h = np.zeros(len(sample_ids), dtype=np.int64)
    h[order[1::2]] = 1
    return h


def halves_of(task: str, sample_ids) -> np.ndarray:
    if task == "pastis":
        return halves_pastis(sample_ids)
    f, want = HALVES[task]
    if sha_file(f) != want:
        raise SystemExit(f"{f} differs from its pinned SHA-256")
    half = json.loads(f.read_text())["half"]
    return np.asarray([int(half[str(s)]) for s in sample_ids], dtype=np.int64)


def best(curve: dict) -> float:
    """The α of the highest value, ties to the lower α (ascending order, strict >)."""
    b, v = None, -np.inf
    for a in sorted(curve):
        if curve[a] > v:
            b, v = a, curve[a]
    return b


def rule(curves_h0: dict, curves_h1: dict, curves_all: dict) -> dict:
    """curves_*: α -> the mean mIoU over the models. The plan's rule."""
    a0, a1 = best(curves_h0), best(curves_h1)
    agree = a0 == a1
    a = a0 if agree else best(curves_all)
    return {"half0": a0, "half1": a1, "agree": bool(agree), "alpha": a,
            "decided_by": "the halves agree" if agree else "the halves differ: the whole val's best mean",
            "edge_flag": bool(a == max(ALPHAS))}


def miou_of(task: str, cm: np.ndarray) -> float:
    return float(T1.miou(cm, T1.IGN[task])) * 100


def curves(task: str, cms: dict, h: np.ndarray) -> dict:
    """{α: (mIoU half 0, half 1, whole)} for one model's per-sample confusions."""
    return {a: (miou_of(task, c[h == 0].sum(0)), miou_of(task, c[h == 1].sum(0)), miou_of(task, c.sum(0)))
            for a, c in cms.items()}


def decide(per_model: dict) -> dict:
    """per_model: name -> {α: (h0, h1, whole)} -> the rule over their means."""
    mean = {i: {a: float(np.mean([m[a][i] for m in per_model.values()])) for a in ALPHAS} for i in range(3)}
    r = rule(mean[0], mean[1], mean[2])
    r["mean_curves"] = {"half0": mean[0], "half1": mean[1], "whole": mean[2]}
    r["models"] = len(per_model)
    return r


# ------------------------------------------------------------------------------------------------ the read
def kit_models(job_script: Path) -> dict:
    out = {}
    for m in re.finditer(r'^M\[([sm]4[2-6]:\w+)\]="(\S+) (\S+) ([0-9a-f]{64})"$', job_script.read_text(), re.M):
        out[m.group(1)] = f"{PL}/{m.group(2)}/{m.group(3)}"
    if len(out) != 20:
        raise SystemExit(f"{job_script}: {len(out)} model lines, not 20")
    return out


def load_model(votes: Path, row: str, seed: int, task: str, M: dict, labels: tuple) -> tuple:
    d = votes / f"v{row}{seed}-{GRP[task]}" / task
    meta = json.loads((d / "counts.json").read_text())
    want_ck = M[f"s{seed}:{task}"] if row == "s" else M[f"m{seed}:any"]
    probs = []
    if meta.get("split") != "val" or meta.get("task") != task:
        probs.append(f"split {meta.get('split')} task {meta.get('task')}")
    if meta.get("pass") is not True:
        probs.append("validity 4 did not pass")
    if meta.get("record", {}).get("checkpoint") != want_ck:
        probs.append(f"checkpoint {meta.get('record', {}).get('checkpoint')}, not the kit's {want_ck}")
    if probs:
        raise SystemExit(f"{d}: " + "; ".join(probs))
    counts = np.load(d / SRC[task], mmap_mode="r")
    sids = meta["samples"]
    if len(sids) != N_SAMPLES[task] or len(counts) != len(sids):
        raise SystemExit(f"{d}: {len(sids)} samples, {len(counts)} count rows, not {N_SAMPLES[task]}")
    lab = T1.lookup(task, labels[0], labels[1], sids)
    cms = {a: T1.cms_of(task, counts, lab, a) for a in ALPHAS}
    return sids, cms, meta["gpu"], str(d)


def cmd_read(a) -> int:
    votes, out = Path(a.votes), Path(a.out)
    M = kit_models(Path(a.job_script))
    res = {"rule": "docs/plans/paper_c_thread1.md, C1.5, The α refit (pre-registered 13 Dec 2026, 16:48)",
           "alphas": list(ALPHAS), "t1_alpha": {t: T1.ALPHA[t][T1.HEADLINE[t]] for t in TASKS}, "tasks": {},
           "script_sha256": sha_file(Path(__file__)), "t1_test_read_sha256": sha_file(Path(T1.__file__))}
    gpus = set()
    for task in TASKS:
        labels = T1.labels_split(task, "val")
        per_model, sids0, src = {}, None, {}
        for row in ROWS:
            for seed in SEEDS:
                sids, cms, gpu, d = load_model(votes, row, seed, task, M, labels)
                if sids0 is None:
                    sids0 = sids
                elif sids != sids0:
                    raise SystemExit(f"{d}: its samples are not the first model's, in order")
                h = halves_of(task, sids)
                per_model[f"{row}{seed}"] = curves(task, cms, h)
                gpus.add(gpu)
                src[f"{row}{seed}"] = d
                print(f"{task} {row}{seed}: " + ", ".join(f"{x:g}: {per_model[f'{row}{seed}'][x][2]:.2f}" for x in ALPHAS),
                      flush=True)
        h = halves_of(task, sids0)
        r = decide(per_model)
        r["half_sizes"] = [int((h == 0).sum()), int((h == 1).sum())]
        r["beside"] = {
            "rows": {row: decide({k: v for k, v in per_model.items() if k[0] == row}) for row in ROWS},
            "models": {k: rule({x: v[x][0] for x in ALPHAS}, {x: v[x][1] for x in ALPHAS}, {x: v[x][2] for x in ALPHAS})
                       for k, v in per_model.items()},
            "t1_alpha": T1.ALPHA[task][T1.HEADLINE[task]],
        }
        r["per_model_curves"] = {k: {str(x): list(v[x]) for x in ALPHAS} for k, v in per_model.items()}
        r["sources"] = src
        res["tasks"][task] = r
    res["one_card"] = len(gpus) == 1
    res["gpus"] = sorted(gpus)
    if not res["one_card"]:
        raise SystemExit(f"the counts come from more than one kind of card: {sorted(gpus)}")
    res["alpha"] = {t: res["tasks"][t]["alpha"] for t in TASKS}
    res["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "alpha.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "alpha.md").write_text(render(res))
    print(render(res), flush=True)
    return 0


def render(res: dict) -> str:
    L = ["# C1.5's α refit: the read", "", f"Rule: {res['rule']}. Grid {res['alphas']}; the counts on {res['gpus']}.", ""]
    for t, r in res["tasks"].items():
        L.append(f"## {t}: α = {r['alpha']} ({r['decided_by']}; halves {r['half0']} / {r['half1']}, sizes "
                 f"{r['half_sizes']}){' — at the grid end, flagged' if r['edge_flag'] else ''}; T1's α "
                 f"{r['beside']['t1_alpha']}")
        L.append("")
        L.append("| α | mean half 0 | mean half 1 | mean whole val |")
        L.append("|---|---|---|---|")
        for x in res["alphas"]:
            mc = r["mean_curves"]
            L.append(f"| {x} | {mc['half0'][x]:.3f} | {mc['half1'][x]:.3f} | {mc['whole'][x]:.3f} |")
        rows = r["beside"]["rows"]
        L.append("")
        L.append("Beside: " + "; ".join(f"row {k}: {v['alpha']} (halves {v['half0']} / {v['half1']})" for k, v in rows.items())
                 + "; models: " + ", ".join(f"{k} {v['alpha']}" for k, v in r["beside"]["models"].items()))
        L.append("")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ the check
def cmd_check(a) -> int:
    ok = True
    rec = {}

    def case(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        rec[name] = {"pass": bool(cond), "detail": detail}
        print(f"{'PASS' if cond else 'FAIL'}  {name}{': ' + detail if detail else ''}", flush=True)

    # C1: T1's references at T1's α
    refs = T1.val_refs()
    labs = {t: T1.labels_split(t, "val") for t in TASKS}
    for name in T1.MODELS:
        task, cts, sids = T1.val_counts(name)
        lab = T1.lookup(task, *labs[task], sids)
        for m, ref in refs[name].items():
            got = miou_of(task, T1.cms_of(task, cts[T1.SOURCE[m]], lab, T1.ALPHA[task][m]).sum(0))
            case(f"C1 {name} {m}", abs(got - ref) <= 1e-6, f"{got:.6f} vs T1's {ref:.6f}")
        hm = T1.HEADLINE[task] if T1.HEADLINE[task] in refs[name] else list(refs[name])[0]
        ctl = miou_of(task, T1.cms_of(task, cts[T1.SOURCE[hm]], np.roll(lab, 1, axis=0), T1.ALPHA[task][hm]).sum(0))
        case(f"C1 control {name}: labels one sample off", ctl < refs[name][hm] - 10.0, f"{ctl:.2f}")
    # C2: A2 step 7.0e's frequency-corrected TTA-64
    r70 = json.loads((A2 / "step70e/read.json").read_text())["test3"]["tta64_freq"]
    d = A2 / "step70e/votes/p7etta_20261127_004451"
    vj = json.loads((d / "views.json").read_text())
    tta, _ = T1.pastis_counts(np.load(d / "classmaps.npy", mmap_mode="r"), vj["k"])
    sids = [vj["sample_id"][8 * i] for i in range(len(tta))]
    lab = T1.lookup("pastis", *labs["pastis"], sids)
    cms = {x: T1.cms_of("pastis", tta, lab, x) for x in ALPHAS}
    h = halves_of("pastis", sids)
    cv = curves("pastis", cms, h)
    for x in ALPHAS:
        case(f"C2 p7etta whole val at α {x}", abs(cv[x][2] - r70["by_alpha"][str(x)]) <= 1e-6,
             f"{cv[x][2]:.6f} vs 7.0e's {r70['by_alpha'][str(x)]:.6f}")
    r = rule({x: cv[x][0] for x in ALPHAS}, {x: cv[x][1] for x in ALPHAS}, {x: cv[x][2] for x in ALPHAS})
    case("C2 p7etta each half's α", [r["half0"], r["half1"]] == [r70["chosen"]["0"], r70["chosen"]["1"]],
         f"{r['half0']} / {r['half1']} vs 7.0e's {r70['chosen']}")
    hr = np.random.default_rng(0).permutation(h)
    cr = curves("pastis", cms, hr)
    case("C2 control: a random split moves a half's curve",
         max(abs(cr[x][0] - cv[x][0]) for x in ALPHAS) > 0.05, f"max |Δ| {max(abs(cr[x][0] - cv[x][0]) for x in ALPHAS):.3f}")
    # C3: the halves
    for t in ("cloudsen12", "kurosiwo"):
        f, want = HALVES[t]
        hh = json.loads(f.read_text())["half"]
        n0 = sum(1 for v in hh.values() if v == 0)
        case(f"C3 {t}'s halves file", sha_file(f) == want and len(hh) == N_SAMPLES[t]
             and abs(n0 - (len(hh) - n0)) <= 1, f"{len(hh)} samples, {n0} / {len(hh) - n0}")
    pid = list(map(str, labs["pastis"][1]))
    import step70e_read as R70
    hp = halves_pastis(pid)
    case("C3 PASTIS-7's halves", len(pid) == 482 and int(hp.sum()) == 241 and np.array_equal(hp, R70.halves(pid)),
         f"{len(pid)} patches, {int((hp == 0).sum())} / {int(hp.sum())}, step70e_read.halves equal")
    # C4: the rule on made-up curves
    up = {0.0: 1, 0.25: 2, 0.5: 3, 0.75: 2, 1.0: 1}
    r = rule(up, up, up)
    case("C4 agreement", r["alpha"] == 0.5 and r["agree"], str(r))
    r = rule(up, {0.0: 1, 0.25: 4, 0.5: 3, 0.75: 2, 1.0: 1}, {0.0: 1, 0.25: 2, 0.5: 2.5, 0.75: 2, 1.0: 1})
    case("C4 disagreement: the whole val decides", r["alpha"] == 0.5 and not r["agree"] and r["half1"] == 0.25, str(r))
    r = rule({0.0: 2, 0.25: 2, 0.5: 1, 0.75: 1, 1.0: 1}, {0.0: 2, 0.25: 2, 0.5: 1, 0.75: 1, 1.0: 1}, up)
    case("C4 ties to the lower α", r["alpha"] == 0.0, str(r))
    r = rule({0.0: 1, 0.25: 2, 0.5: 3, 0.75: 4, 1.0: 5}, {0.0: 1, 0.25: 2, 0.5: 3, 0.75: 4, 1.0: 5}, up)
    case("C4 the edge flagged", r["alpha"] == 1.0 and r["edge_flag"], str(r))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec_all = {"pass": bool(ok), "cases": rec, "script_sha256": sha_file(Path(__file__)),
               "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "check.json").write_text(json.dumps(rec_all, indent=1) + "\n")
    print(f"check {'PASS' if ok else 'FAIL'} -> {out / 'check.json'}", flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["read", "check"])
    ap.add_argument("--votes", default=str(VOTES))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--job-script", default=str(JOB))
    a = ap.parse_args()
    sys.exit({"read": cmd_read, "check": cmd_check}[a.cmd](a))


if __name__ == "__main__":
    main()
