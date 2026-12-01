#!/usr/bin/env python
"""BEN v2 optimisation: the training rule's read of one run against T6 (docs/plans/a4_ben_v2_optimize.md; `.venv`, CPU).

    python eo/experiments/bigearthnet/benv2_opt_read.py run <run-id> [--name O2] [--out DIR]
    python eo/experiments/bigearthnet/benv2_opt_read.py votes <tag> <checkpoint-S2> <checkpoint-S1S2> [--name O4b]
    python eo/experiments/bigearthnet/benv2_opt_read.py seeds <run> [<run> ...] [--name O7] [--out DIR]

`run`: the run's per-epoch val decodes (/data/enric/reports/benv2/opt/val/<run>/<checkpoint>/val/{S2,S1S2}.npz, K = 8):
each row's best epoch (macro F1 at 0.5 on the Rao-Blackwellized marginal), the search score (the mean of the two rows),
and the TRAINING RULE: gains iff >= 63.93, costs iff <= 62.93, else level (T6's 63.43 +- 0.5). Beside: each row's
last-epoch score, a paired bootstrap of each row's best epoch against T6's (1,000 resamples, seed 0), the rare- and
common-group means, per class, the val CE curve, and O0 (T6 at seed 43) when it exists.
`votes`: O4b's voting (ledger #15): TTA-64 (views 0-7, K = 8 each, marginals averaged) against K = 64 at view 0, each row at
the given checkpoint; gains iff the paired bootstrap's lower end > 0; costs on the mirror; else level.
`seeds`: O7, the seeds of one configuration (read_seeds): each seed's save chosen at K = 8, its K = 64 read, and per row the
mean, standard deviation and range over the seeds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from eo.experiments.bigearthnet import benv2_opt_infer as I  # noqa: E402

OPT = I.OPT
T6 = f"a4bt6_{I.STAMP}"
T6_SEARCH = 63.43
BAR = 0.5
RUNS = Path("/data/enric/runs/pretrain/phase6")
RARE = [1, 11, 12, 14, 15, 16]
COMMON = [2, 4, 5, 6, 8, 9, 10, 13, 18]


def run_root(run):
    return I.STEP6 / "val" if run.startswith("a4bt") else OPT / "val"


def per_epoch(run):
    out = {}
    for ck in I.epochs(run, run_root(run)):
        for row in ("S2", "S1S2"):
            p = ck / "val" / f"{row}.npz"
            if p.exists():
                z = I.load(p)
                y, s = z["truth"].astype(bool), z["marginal"].astype(np.float64)
                f1 = I.per_class_f1(y, s > 0.5)
                out.setdefault(row, []).append(dict(ck=ck.name, step=int(ck.name.split("-")[1]), macro=100 * f1.mean(),
                                                    rare=100 * f1[RARE].mean(), common=100 * f1[COMMON].mean(),
                                                    y=y, s=s, rows=z["rows"], f1=f1))
    return out


def row_scores(ep):
    best = {r: max(v, key=lambda e: e["macro"]) for r, v in ep.items()}
    last = {r: v[-1] for r, v in ep.items()}
    return best, last


def ce_curve(run):
    p = RUNS / run / "trainer_state.json"
    if not p.exists():
        return None
    st = json.loads(p.read_text())
    return [(x["step"], round(x["eval_loss"], 4)) for x in st["log_history"] if "eval_loss" in x]


def verdict(score):
    return "gains" if score >= T6_SEARCH + BAR - 1e-9 else "costs" if score <= T6_SEARCH - BAR + 1e-9 else "level"


def read_run(run, name, out: Path):
    ep, ep6 = per_epoch(run), per_epoch(T6)
    if set(ep) != {"S2", "S1S2"}:
        raise SystemExit(f"{run}: decodes for {sorted(ep)} only")
    best, last = row_scores(ep)
    best6, last6 = row_scores(ep6)
    search = (best["S2"]["macro"] + best["S1S2"]["macro"]) / 2
    res = {"run": run, "name": name, "search": search, "verdict": verdict(search), "t6_search": T6_SEARCH,
           "rows": {}, "epochs": {r: [dict(ck=e["ck"], macro=round(e["macro"], 2), rare=round(e["rare"], 2),
                                           common=round(e["common"], 2)) for e in v] for r, v in ep.items()},
           "val_ce": ce_curve(run)}
    for r in ("S2", "S1S2"):
        b, b6 = best[r], best6[r]
        assert (b["rows"] == b6["rows"]).all() and (b["y"] == b6["y"]).all()
        ci, d = I.boot_delta(b["y"], b["s"] > 0.5, b6["s"] > 0.5)
        res["rows"][r] = dict(best=round(b["macro"], 2), best_ck=b["ck"], last=round(last[r]["macro"], 2),
                              t6_best=round(b6["macro"], 2), t6_last=round(last6[r]["macro"], 2),
                              delta_best=round(d, 2), boot95=[round(x, 2) for x in ci],
                              rare=round(b["rare"], 2), common=round(b["common"], 2),
                              t6_rare=round(b6["rare"], 2), t6_common=round(b6["common"], 2),
                              per_class_delta={I.SHORT[c]: round(100 * (b["f1"][c] - b6["f1"][c]), 1) for c in range(19)})
    o0 = f"a4bo0_s43_{run.split('_', 2)[-1]}" if not run.startswith("a4bo0") else None
    if o0 and (OPT / "val" / o0).exists():
        e0 = per_epoch(o0)
        if set(e0) == {"S2", "S1S2"}:
            b0, _ = row_scores(e0)
            res["o0_seed43_search"] = round(float((b0["S2"]["macro"] + b0["S1S2"]["macro"]) / 2), 2)
            res["o0_minus_t6"] = round(float(res["o0_seed43_search"] - T6_SEARCH), 2)
            res["bar_within_seed_noise"] = bool(abs(res["o0_minus_t6"]) > BAR)
    md = [f"# BEN v2 optimisation, {name}: {run} against T6 (val, K = 8, each row's best epoch)\n",
          f"**Search score {search:.2f}** against T6's {T6_SEARCH}: **{res['verdict']}** (gains iff >= {T6_SEARCH + BAR:.2f}, "
          f"costs iff <= {T6_SEARCH - BAR:.2f}).\n",
          "| row | best (epoch) | last | T6 best / last | Δ best [95%] | rare / common | T6 rare / common |",
          "|---|---|---|---|---|---|---|"]
    for r, v in res["rows"].items():
        md.append(f"| {r} | {v['best']} ({v['best_ck']}) | {v['last']} | {v['t6_best']} / {v['t6_last']} | "
                  f"{v['delta_best']:+.2f} [{v['boot95'][0]:+.2f}, {v['boot95'][1]:+.2f}] | {v['rare']} / {v['common']} | "
                  f"{v['t6_rare']} / {v['t6_common']} |")
    if "o0_seed43_search" in res:
        md.append(f"\nO0 (T6 at seed 43): search {res['o0_seed43_search']} ({res['o0_minus_t6']:+.2f} from T6); the 0.5 bar is "
                  f"{'WITHIN' if res['bar_within_seed_noise'] else 'outside'} the seed noise.")
    md.append("\nPer epoch (macro / rare / common):")
    for r, v in res["epochs"].items():
        md.append(f"- {r}: " + "; ".join(f"{e['ck'].split('-')[1]}: {e['macro']:.2f} / {e['rare']:.1f} / {e['common']:.1f}"
                                         for e in v))
    for r, v in res["rows"].items():
        md.append(f"\nPer class Δ ({r}, best epochs): " + ", ".join(f"{k} {x:+.1f}" for k, x in v["per_class_delta"].items()))
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return res


def read_votes(tag, ck_s2, ck_s12, name, out: Path):
    res, md = {}, [f"# BEN v2 optimisation, {name}: dihedral voting on {tag} (val)\n",
                   "TTA-64 (views 0-7, K = 8 each, marginals averaged) against K = 64 at view 0. Gains iff the paired "
                   "bootstrap's lower end > 0; costs on the mirror; else level. Beside: TTA-8 (each view's first ... the "
                   "views' K = 8 marginals at view 0 only) and per class.\n"]
    for row, ck in (("S2", ck_s2), ("S1S2", ck_s12)):
        d = OPT / "decodes" / tag / ck
        views = [I.load(d / f"view{k}" / f"{row}.npz") for k in range(8)]
        k64 = I.load(d / "k64" / f"{row}.npz") if (d / "k64" / f"{row}.npz").exists() else None
        y = views[0]["truth"].astype(bool)
        for z in views:
            assert (z["rows"] == views[0]["rows"]).all()
        tta = np.mean([z["marginal"] for z in views], 0)
        v0 = views[0]["marginal"]
        entry = dict(tta64=I.macro(y, tta > 0.5), view0_k8=I.macro(y, v0 > 0.5),
                     per_view_k8=[round(I.macro(y, z["marginal"] > 0.5), 2) for z in views])
        if k64 is not None:
            assert (k64["rows"] == views[0]["rows"]).all()
            ci, dd = I.boot_delta(y, tta > 0.5, k64["marginal"] > 0.5)
            entry.update(k64=I.macro(y, k64["marginal"] > 0.5), delta=dd, boot95=ci,
                         verdict="gains" if ci[0] > 0 else "costs" if ci[1] < 0 else "level")
        res[row] = entry
        md.append(f"- {row} ({ck}): TTA-64 {entry['tta64']:.2f}; K = 64 at view 0 {entry.get('k64', float('nan')):.2f}; "
                  f"Δ {entry.get('delta', float('nan')):+.2f} {entry.get('boot95')}: **{entry.get('verdict')}**. "
                  f"Per view at K = 8: {entry['per_view_k8']}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return res


def read_seeds(runs, name, out: Path):
    """O7: the seeds of one configuration. Per run and row: the save chosen at K = 8 by the search score's rule (each seed's
    select.json, written by jobs/benv2opt_cell_d8k64.sh, must name the same save), its K = 8 macro F1, and the K = 64 read
    at that save (decodes/<run>/<save>/k64/<row>.npz, with the rows and truth of the K = 8 decode). Per row: the mean,
    standard deviation, minimum and maximum of the K = 64 read over the runs, and its gain over T6's final reads."""
    t6_final = {"S2": 63.53, "S1S2": 63.84}
    per, md = {}, [f"# BEN v2 optimisation, {name}: {len(runs)} seeds of one configuration (val)\n"]
    for run in runs:
        ep = per_epoch(run)
        if set(ep) != {"S2", "S1S2"}:
            raise SystemExit(f"{run}: decodes for {sorted(ep)} only")
        best, _ = row_scores(ep)
        sel_p = OPT / "decodes" / run / "select.json"
        sel = json.loads(sel_p.read_text()) if sel_p.exists() else None
        e = {"search_k8": (best["S2"]["macro"] + best["S1S2"]["macro"]) / 2, "select_json": sel is not None, "rows": {}}
        for r in ("S2", "S1S2"):
            b = best[r]
            if sel is not None and sel[r]["checkpoint"] != b["ck"]:
                raise SystemExit(f"{run} {r}: the job chose {sel[r]['checkpoint']}, the read's rule {b['ck']}")
            z = I.load(OPT / "decodes" / run / b["ck"] / "k64" / f"{r}.npz")
            assert (z["rows"] == b["rows"]).all() and (z["truth"].astype(bool) == b["y"]).all(), (run, r)
            f1 = I.per_class_f1(b["y"], z["marginal"] > 0.5)
            e["rows"][r] = dict(ck=b["ck"], k8=b["macro"], k64=I.macro(b["y"], z["marginal"] > 0.5),
                                rare=100 * f1[RARE].mean(), common=100 * f1[COMMON].mean(), f1=100 * f1)
        per[run] = e
    res = {"name": name, "runs": runs, "per_run": {}, "rows": {}}
    md += ["| run | S2: save, K = 8 → K = 64 | S1+S2: save, K = 8 → K = 64 | search score (K = 8) |", "|---|---|---|---|"]
    for run, e in per.items():
        res["per_run"][run] = {"search_k8": round(e["search_k8"], 2), "select_json": e["select_json"],
                               **{r: {k: (round(v, 2) if k != "ck" else v) for k, v in x.items() if k != "f1"}
                                  for r, x in e["rows"].items()}}
        md.append(f"| {run} | " + " | ".join(f"{x['ck'].split('-')[1]}, {x['k8']:.2f} → {x['k64']:.2f}"
                                            for x in e["rows"].values()) + f" | {e['search_k8']:.2f} |")
    sk8 = np.array([e["search_k8"] for e in per.values()])
    md.append("")
    for r in ("S2", "S1S2"):
        v = np.array([e["rows"][r]["k64"] for e in per.values()])
        k8 = np.array([e["rows"][r]["k8"] for e in per.values()])
        f1 = np.stack([e["rows"][r]["f1"] for e in per.values()])
        res["rows"][r] = dict(k64_mean=round(float(v.mean()), 2), k64_sd=round(float(v.std(ddof=1)), 2) if len(v) > 1 else None,
                              k64_min=round(float(v.min()), 2), k64_max=round(float(v.max()), 2),
                              gain_over_t6_final=round(float(v.mean() - t6_final[r]), 2),
                              k8_mean=round(float(k8.mean()), 2),
                              rare_mean=round(float(np.mean([e["rows"][r]["rare"] for e in per.values()])), 2),
                              common_mean=round(float(np.mean([e["rows"][r]["common"] for e in per.values()])), 2),
                              per_class={I.SHORT[c]: [round(float(f1[:, c].mean()), 1), round(float(f1[:, c].min()), 1),
                                                      round(float(f1[:, c].max()), 1)] for c in range(19)})
        x = res["rows"][r]
        md.append(f"- **{r}: K = 64 mean {x['k64_mean']:.2f}** (sd {x['k64_sd']}, {x['k64_min']:.2f}–{x['k64_max']:.2f}); "
                  f"{x['gain_over_t6_final']:+.2f} over T6's final {t6_final[r]}; K = 8 mean {x['k8_mean']:.2f}; "
                  f"rare / common {x['rare_mean']:.1f} / {x['common_mean']:.1f}.")
    res["search_k8"] = dict(mean=round(float(sk8.mean()), 2), sd=round(float(sk8.std(ddof=1)), 2) if len(sk8) > 1 else None,
                            min=round(float(sk8.min()), 2), max=round(float(sk8.max()), 2),
                            below_gain_line=bool(sk8.mean() < T6_SEARCH + BAR - 1e-9))
    s = res["search_k8"]
    md.append(f"- Search score (K = 8): mean {s['mean']:.2f} (sd {s['sd']}, {s['min']:.2f}–{s['max']:.2f}); "
              f"{'BELOW' if s['below_gain_line'] else 'not below'} the training rule's gain line {T6_SEARCH + BAR:.2f}.")
    for r in ("S2", "S1S2"):
        md.append(f"\nPer class, {r} (K = 64: mean [min, max]): " + ", ".join(
            f"{k} {v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]" for k, v in res["rows"][r]["per_class"].items()))
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("run", "votes", "seeds"))
    ap.add_argument("args", nargs="+")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.what == "run":
        run = a.args[0]
        read_run(run, a.name or run, a.out or OPT / "reads" / run)
    elif a.what == "seeds":
        read_seeds(a.args, a.name or "seeds", a.out or OPT / "reads" / "seeds")
    else:
        tag, c2, c12 = a.args
        read_votes(tag, c2, c12, a.name or "votes", a.out or OPT / "reads" / f"votes_{tag}")


if __name__ == "__main__":
    main()
