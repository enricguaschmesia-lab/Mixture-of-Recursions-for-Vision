#!/usr/bin/env python
"""BEN v2 optimisation, O1: where the macro F1 is lost, from the stored val decodes only (CPU, `.venv`).

Descriptive: it decides nothing and fits nothing that a reported configuration could use. It reads Step 6's val
decodes (eval_ben.py's npz: rows, truth, greedy, marginal, sample_freq, slot_mass), the runs' trainer_state.json and
BEN v2's train labels, and writes /data/enric/reports/benv2/opt/o1_diag/diag.{json,md}.

    python eo/experiments/bigearthnet/benv2_opt_diag.py [--out DIR]

Sections: per-class scores against frequency; the macro shortfall by frequency group; set sizes; calibration of the
Rao-Blackwellized marginal; greedy against marginal and K; conditions, the date and the epochs; the curves; a first
look at the canonical order from the greedy paths; and the val-sampling noise (bootstrap over patches). Test labels
are never opened (labels19.npy's test rows are -1 and are not used).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from eo.ben import labels as L  # noqa: E402
from eo.eval import ben as E  # noqa: E402

ROOT = Path("/data/enric/reports/benv2/step6")
RUNS = Path("/data/enric/runs/pretrain/phase6")
TOK = Path("/data/enric/data/geobench2/benv2/tok")
STAMP = "s42_20261130_1423"
FINAL = f"a4bt6_{STAMP}"
#: the final configuration's reads (A4 plan, Step 6 (c)): row -> (checkpoint, K, path)
FINAL_READ = {
    "S2": ("checkpoint-3443", 64, ROOT / "val_k/k64" / FINAL / "checkpoint-3443/val/S2.npz"),
    "S1S2": ("checkpoint-3756", 8, ROOT / "val" / FINAL / "checkpoint-3756/val/S1S2.npz"),
}
SHORT = ["urban", "industrial", "arable", "perm.crops", "pastures", "complex", "agri+nat", "agro-forestry",
         "broad-leaved", "coniferous", "mixed", "nat.grassland", "moors", "transitional", "beaches",
         "inland wetl.", "coastal wetl.", "inland waters", "marine"]
GROUPS = {"rare (<1000 train)": lambda n: n < 1000, "mid (1000-3000)": lambda n: (n >= 1000) & (n < 3000),
          "common (>=3000)": lambda n: n >= 3000}


def load(p):
    z = np.load(p)
    return {k: z[k] for k in z.files}


def per_class(y, s, thr=0.5):
    pred = s > thr
    tp = (y & pred).sum(0).astype(float)
    fp = (~y & pred).sum(0).astype(float)
    fn = (y & ~pred).sum(0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
    f1 = np.asarray(E.f1_macro_tm(y, pred)["per_class_f1"])
    return dict(tp=tp, fp=fp, fn=fn, prec=prec, rec=rec, f1=f1, pred_pos=pred.sum(0), pos=y.sum(0))


def best_f1(y, s):
    """Per class, the best F1 over every threshold (in-sample oracle) and where: a ceiling, never a procedure."""
    out_f, out_t = [], []
    for c in range(y.shape[1]):
        o = np.argsort(-s[:, c], kind="mergesort")
        yy, ss = y[o, c], s[o, c]
        tp = np.cumsum(yy)
        k = np.arange(1, len(yy) + 1)
        P = yy.sum()
        f = 2 * tp / (k + P)
        # only cut where the score changes
        cut = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
        j = cut[np.argmax(f[cut])]
        out_f.append(float(f[j]))
        out_t.append(float(ss[j]))
    return np.array(out_f), np.array(out_t)


def macro(y, s, thr=0.5):
    return 100 * E.f1_macro_tm(y, s > thr)["macro_f1"]


def boot_macro(y, s, n=1000, seed=0, s2=None):
    rng = np.random.default_rng(seed)
    N = len(y)
    out = []
    for _ in range(n):
        i = rng.integers(0, N, N)
        a = macro(y[i], s[i])
        out.append(a if s2 is None else a - macro(y[i], s2[i]))
    return np.percentile(out, [2.5, 97.5]).tolist(), float(np.std(out))


def calib(y, s, edges):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s >= lo) & (s < hi)
        if m.sum():
            rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), mean_s=float(s[m].mean()), freq=float(y[m].mean())))
    return rows


def ece(y, s, edges):
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s >= lo) & (s < hi)
        if m.sum():
            tot += m.sum() * abs(s[m].mean() - y[m].mean())
    return float(tot / y.size)


def epochs_of(run):
    d = ROOT / "val" / run
    cks = sorted((p for p in d.glob("checkpoint-*")), key=lambda p: int(p.name.split("-")[1]))
    return cks


def curves(run):
    st = json.loads((RUNS / run / "trainer_state.json").read_text())
    tr, ev, lr = [], [], []
    for x in st["log_history"]:
        if "loss" in x and "step" in x and "learning_rate" in x:
            tr.append((x["step"], x["loss"], x.get("loss_BEN")))
            lr.append((x["step"], x["learning_rate"]))
        if "eval_loss" in x:
            ev.append((x["step"], x["eval_loss"]))
    return tr, ev, lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/data/enric/reports/benv2/opt/o1_diag"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    md, js = [], {}

    lab = np.load(TOK / "labels19.npy")
    import pandas as pd
    idx = pd.read_parquet(TOK / "index.parquet")
    split = idx["split"].astype(str).to_numpy()
    ytr = lab[split == "train"].astype(bool)
    n_tr = ytr.sum(0)
    f_tr = n_tr / len(ytr)
    js["train_counts"] = n_tr.tolist()
    md.append("# BEN v2 optimisation, O1: where the macro F1 is lost (val, stored decodes)\n")

    # ------------------------------------------------------------------ A: per class, the final configuration
    finals = {}
    for row, (ck, k, p) in FINAL_READ.items():
        z = load(p)
        y, s = z["truth"].astype(bool), z["marginal"].astype(np.float64)
        finals[row] = (y, s, z)
        pc = per_class(y, s)
        bf, bt = best_f1(y, s)
        ap_ = np.array(E.map_scores(y, s)["per_class_ap"])
        g = per_class(y, z["greedy"].astype(float))
        mac = macro(y, s)
        ci, sd = boot_macro(y, s)
        js[f"final_{row}"] = dict(checkpoint=ck, k=k, macro=mac, boot95=ci, boot_sd=sd,
                                  oracle_macro=100 * bf.mean(), greedy_macro=100 * g["f1"].mean(),
                                  per_class={SHORT[c]: dict(train=int(n_tr[c]), val_pos=int(pc["pos"][c]),
                                                            pred_pos=int(pc["pred_pos"][c]), prec=float(pc["prec"][c]),
                                                            rec=float(pc["rec"][c]), f1=float(pc["f1"][c]),
                                                            ap=float(ap_[c]), oracle_f1=float(bf[c]),
                                                            oracle_thr=float(bt[c]), greedy_f1=float(g["f1"][c]))
                                             for c in range(19)})
        md.append(f"## A. Per class, final configuration, row {row} ({ck}, K = {k})\n")
        md.append(f"Macro F1 at 0.5: **{mac:.2f}** (bootstrap over val patches, 95%: [{ci[0]:.2f}, {ci[1]:.2f}], "
                  f"SD {sd:.2f}). Greedy set: {100 * g['f1'].mean():.2f}. In-sample oracle per-class threshold "
                  f"(a ceiling, not a procedure): {100 * bf.mean():.2f}.\n")
        md.append("| # | class | train | val pos | pred pos | precision | recall | F1@0.5 | AP | oracle F1 (thr) | greedy F1 |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for c in range(19):
            md.append(f"| {c} | {SHORT[c]} | {n_tr[c]} | {int(pc['pos'][c])} | {int(pc['pred_pos'][c])} | "
                      f"{100 * pc['prec'][c]:.1f} | {100 * pc['rec'][c]:.1f} | {100 * pc['f1'][c]:.1f} | "
                      f"{100 * ap_[c]:.1f} | {100 * bf[c]:.1f} ({bt[c]:.2f}) | {100 * g['f1'][c]:.1f} |")
        md.append("")

        # -------------------------------------------------------------- B: the macro shortfall by group
        md.append(f"### B. Macro shortfall by frequency group, row {row}\n")
        md.append("| group | classes | mean F1@0.5 | mean oracle F1 | mean AP | share of (100 − macro) | "
                  "pred/true positives |")
        md.append("|---|---|---|---|---|---|---|")
        short_tot = (1 - pc["f1"]).sum()
        grp = {}
        for gname, fn_ in GROUPS.items():
            m = fn_(n_tr)
            grp[gname] = dict(classes=[SHORT[c] for c in np.flatnonzero(m)], f1=float(pc["f1"][m].mean()),
                              oracle=float(bf[m].mean()), ap=float(ap_[m].mean()),
                              share=float((1 - pc["f1"][m]).sum() / short_tot),
                              pred_over_true=float(pc["pred_pos"][m].sum() / pc["pos"][m].sum()))
            md.append(f"| {gname} | {int(m.sum())} | {100 * grp[gname]['f1']:.1f} | {100 * grp[gname]['oracle']:.1f} | "
                      f"{100 * grp[gname]['ap']:.1f} | {100 * grp[gname]['share']:.0f}% | "
                      f"{grp[gname]['pred_over_true']:.2f} |")
        rare = GROUPS["rare (<1000 train)"](n_tr)
        lift = (pc["f1"][~rare].mean() * rare.sum() + pc["f1"][~rare].sum()) / 19 * 100
        js[f"final_{row}"]["groups"] = grp
        js[f"final_{row}"]["macro_if_rare_at_others_mean"] = lift
        md.append(f"\nIf the 6 rare classes scored the mean of the other 13 ({100 * pc['f1'][~rare].mean():.1f}), "
                  f"macro F1 would read {lift:.2f} (+{lift - mac:.2f}).\n")

        # -------------------------------------------------------------- C: set sizes
        ts = y.sum(1)
        ps = (s > 0.5).sum(1)
        gs = z["greedy"].sum(1)
        es = np.minimum(s, 1).sum(1)
        js[f"final_{row}"]["sizes"] = dict(true_mean=float(ts.mean()), pred_mean=float(ps.mean()),
                                           greedy_mean=float(gs.mean()), expected_mean=float(es.mean()),
                                           frac_pred_lt_true=float((ps < ts).mean()),
                                           frac_pred_gt_true=float((ps > ts).mean()),
                                           frac_pred_eq_true=float((ps == ts).mean()),
                                           exact_set=float(((s > 0.5) == y).all(1).mean()))
        md.append(f"### C. Set sizes, row {row}\n")
        md.append(f"True {ts.mean():.3f} labels a patch; predicted (marginal > 0.5) {ps.mean():.3f}; greedy "
                  f"{gs.mean():.3f}; the marginals' sum (capped at 1 each) {es.mean():.3f}. Predicted fewer than true "
                  f"on {100 * (ps < ts).mean():.1f}% of patches, more on {100 * (ps > ts).mean():.1f}%, as many on "
                  f"{100 * (ps == ts).mean():.1f}%. Exact set: {100 * ((s > 0.5) == y).all(1).mean():.1f}%.\n")
        tab = np.zeros((8, 8), int)
        for t_, p_ in zip(np.minimum(ts, 7), np.minimum(ps, 7)):
            tab[t_, p_] += 1
        js[f"final_{row}"]["size_table_true_by_pred"] = tab.tolist()
        md.append("| true \\ pred | " + " | ".join(str(i) if i < 7 else "7+" for i in range(8)) + " |")
        md.append("|---" * 9 + "|")
        for i in range(8):
            md.append(f"| {i if i < 7 else '7+'} | " + " | ".join(str(v) for v in tab[i]) + " |")
        md.append("")

        # -------------------------------------------------------------- D: calibration
        edges = [0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.0001, 10]
        cal = calib(y, s, edges)
        js[f"final_{row}"]["calibration"] = cal
        js[f"final_{row}"]["ece"] = ece(y, s, edges)
        js[f"final_{row}"]["frac_marginal_gt1"] = float((s > 1.0001).mean())
        md.append(f"### D. Calibration of the marginal, row {row} (all patch × class pairs)\n")
        md.append(f"ECE {ece(y, s, edges):.4f}; marginals above 1: {100 * (s > 1.0001).mean():.2f}% of pairs.\n")
        md.append("| marginal bin | pairs | mean marginal | frequency |")
        md.append("|---|---|---|---|")
        for r in cal:
            md.append(f"| [{r['lo']}, {r['hi']}) | {r['n']} | {r['mean_s']:.3f} | {r['freq']:.3f} |")
        md.append("")
        md.append("Per group: mean marginal on positives / on negatives, and the mean marginal against the val "
                  "frequency (all pairs), plus the frequency of positives among pairs in [0.3, 0.5).\n")
        md.append("| group | mean s on positives | mean s on negatives | mean s / val frequency | freq in [0.3, 0.5) | "
                  "freq in [0.5, 0.7) |")
        md.append("|---|---|---|---|---|---|")
        gcal = {}
        for gname, fn_ in GROUPS.items():
            m = fn_(n_tr)
            yy, ss = y[:, m], s[:, m]
            mid = (ss >= .3) & (ss < .5)
            hi = (ss >= .5) & (ss < .7)
            gcal[gname] = dict(pos=float(ss[yy].mean()), neg=float(ss[~yy].mean()),
                               ratio=float(ss.mean() / yy.mean()),
                               freq_03_05=float(yy[mid].mean()) if mid.sum() else None, n_03_05=int(mid.sum()),
                               freq_05_07=float(yy[hi].mean()) if hi.sum() else None, n_05_07=int(hi.sum()))
            md.append(f"| {gname} | {gcal[gname]['pos']:.3f} | {gcal[gname]['neg']:.4f} | {gcal[gname]['ratio']:.3f} | "
                      f"{gcal[gname]['freq_03_05']:.3f} (n={mid.sum()}) | {gcal[gname]['freq_05_07']:.3f} (n={hi.sum()}) |")
        js[f"final_{row}"]["group_calibration"] = gcal
        md.append("")

    # ------------------------------------------------------------------ E: greedy, K
    md.append("## E. Greedy against marginal, and K (final checkpoints)\n")
    md.append("| row | checkpoint | greedy | K = 8 | K = 16 | K = 64 |")
    md.append("|---|---|---|---|---|---|")
    kres = {}
    for row, ck in (("S2", "checkpoint-3443"), ("S1S2", "checkpoint-3756")):
        rr = {}
        z8 = load(ROOT / "val" / FINAL / ck / "val" / f"{row}.npz")
        y = z8["truth"].astype(bool)
        rr["greedy"] = macro(y, z8["greedy"].astype(float))
        rr["k8"] = macro(y, z8["marginal"])
        pcs = {"k8": per_class(y, z8["marginal"])["f1"]}
        for k in (16, 64):
            p = ROOT / f"val_k/k{k}" / FINAL / ck / "val" / f"{row}.npz"
            if p.exists():
                zk = load(p)
                assert (zk["rows"] == z8["rows"]).all()
                rr[f"k{k}"] = macro(y, zk["marginal"])
                pcs[f"k{k}"] = per_class(y, zk["marginal"])["f1"]
        kres[row] = rr
        if "k64" in pcs:
            d = 100 * (pcs["k64"] - pcs["k8"])
            rr["per_class_k64_minus_k8"] = {SHORT[c]: float(d[c]) for c in range(19)}
            rr["per_class_abs_k64_k8_mean"] = float(np.abs(d).mean())
        md.append(f"| {row} | {ck} | {rr['greedy']:.2f} | {rr['k8']:.2f} | {rr.get('k16', float('nan')):.2f} | "
                  f"{rr.get('k64', float('nan')):.2f} |")
    js["k"] = kres
    md.append("\nPer-class |F1(K=64) − F1(K=8)|, mean over classes: " + ", ".join(
        f"{r} {kres[r].get('per_class_abs_k64_k8_mean', float('nan')):.2f}" for r in kres) + " points.\n")

    # ------------------------------------------------------------------ F: conditions, date, epochs
    md.append("## F. Epochs, conditions and the date (K = 8, each epoch's val decode)\n")
    md.append("| run | row | " + " | ".join(f"e{e}" for e in range(1, 13)) + " |")
    md.append("|---|---|" + "---|" * 12)
    traj = {}
    for t in (1, 2, 3, 4, 5, 6):
        run = f"a4bt{t}_{STAMP}"
        for row in ("S2", "S1S2"):
            vals, rare_v, com_v = [], [], []
            for ck in epochs_of(run):
                p = ck / "val" / f"{row}.npz"
                if not p.exists():
                    continue
                z = load(p)
                y = z["truth"].astype(bool)
                f = per_class(y, z["marginal"])["f1"]
                vals.append(100 * f.mean())
                rare = GROUPS["rare (<1000 train)"](n_tr)
                rare_v.append(100 * f[rare].mean())
                com_v.append(100 * f[GROUPS["common (>=3000)"](n_tr)].mean())
            traj[f"T{t}_{row}"] = dict(macro=vals, rare=rare_v, common=com_v)
            md.append(f"| T{t} | {row} | " + " | ".join(f"{v:.2f}" for v in vals) + " |" * (13 - len(vals)))
    js["epochs"] = traj
    md.append("\nRare-group (6 classes) and common-group (9) mean F1 by epoch, T3 and T6:\n")
    for key in ("T3_S2", "T6_S2", "T3_S1S2", "T6_S1S2"):
        md.append(f"- {key}: rare " + ", ".join(f"{v:.1f}" for v in traj[key]["rare"]) + "; common " +
                  ", ".join(f"{v:.1f}" for v in traj[key]["common"]))
    md.append("")

    # S2 against S1S2 and T3 against T6, per class (each at its best K = 8 epoch)
    def best_epoch(run, row):
        best = None
        for ck in epochs_of(run):
            p = ck / "val" / f"{row}.npz"
            if p.exists():
                z = load(p)
                m = macro(z["truth"].astype(bool), z["marginal"])
                if best is None or m > best[0]:
                    best = (m, ck.name, z)
        return best

    md.append("Per class at each run's best K = 8 epoch (F1@0.5):\n")
    md.append("| class | train | T3 S2 | T6 S2 | T3 S1S2 | T6 S1S2 | T6 S1S2 − S2 | date effect S2 | date effect S1S2 |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    bes = {(t, r): best_epoch(f"a4bt{t}_{STAMP}", r) for t in (3, 6) for r in ("S2", "S1S2")}
    pcf = {k: per_class(v[2]["truth"].astype(bool), v[2]["marginal"])["f1"] for k, v in bes.items()}
    for c in range(19):
        md.append(f"| {SHORT[c]} | {n_tr[c]} | {100 * pcf[(3, 'S2')][c]:.1f} | {100 * pcf[(6, 'S2')][c]:.1f} | "
                  f"{100 * pcf[(3, 'S1S2')][c]:.1f} | {100 * pcf[(6, 'S1S2')][c]:.1f} | "
                  f"{100 * (pcf[(6, 'S1S2')][c] - pcf[(6, 'S2')][c]):+.1f} | "
                  f"{100 * (pcf[(6, 'S2')][c] - pcf[(3, 'S2')][c]):+.1f} | "
                  f"{100 * (pcf[(6, 'S1S2')][c] - pcf[(3, 'S1S2')][c]):+.1f} |")
    js["best_epochs"] = {f"T{t}_{r}": dict(macro=v[0], checkpoint=v[1]) for (t, r), v in bes.items()}
    # paired bootstrap of the date effect
    for r in ("S2", "S1S2"):
        z3, z6 = bes[(3, r)][2], bes[(6, r)][2]
        assert (z3["rows"] == z6["rows"]).all()
        ci, sd = boot_macro(z6["truth"].astype(bool), z6["marginal"], s2=z3["marginal"])
        js["best_epochs"][f"date_effect_{r}"] = dict(delta=bes[(6, r)][0] - bes[(3, r)][0], boot95=ci, sd=sd)
        md.append(f"\nDate effect, {r}: {bes[(6, r)][0] - bes[(3, r)][0]:+.2f}, paired bootstrap 95% [{ci[0]:+.2f}, "
                  f"{ci[1]:+.2f}] (val sampling only, not seed noise).")
    md.append("")

    # ------------------------------------------------------------------ G: curves
    md.append("## G. Curves: train loss, val teacher-forced CE and LR (per epoch)\n")
    cur = {}
    for t in (1, 3, 5, 6):
        run = f"a4bt{t}_{STAMP}"
        tr, ev, lr = curves(run)
        spe = 313
        tr_ep = {}
        for st_, l_, lb in tr:
            e = (st_ - 1) // spe + 1
            tr_ep.setdefault(e, []).append(l_)
        ev_d = dict(ev)
        lr_d = dict(lr)
        rowsd = []
        for e in sorted(tr_ep):
            step = e * spe
            near = min(ev_d, key=lambda s_: abs(s_ - step)) if ev_d else None   # evals every 156 steps: the nearest
            rowsd.append(dict(epoch=e, train_loss=float(np.mean(tr_ep[e])),
                              val_ce=float(ev_d[near]) if near is not None and abs(near - step) <= 20 else None,
                              val_ce_step=near,
                              lr_end=float(lr_d[max(k for k in lr_d if k <= step)]) if any(k <= step for k in lr_d) else None))
        cur[f"T{t}"] = rowsd
        md.append(f"**T{t}** (epoch: train loss / val CE / LR at its end): " + "; ".join(
            f"{r['epoch']}: {r['train_loss']:.3f} / {r['val_ce'] if r['val_ce'] is None else round(r['val_ce'], 3)} / "
            f"{r['lr_end']:.1e}" for r in rowsd))
        md.append("")
    js["curves"] = cur

    # ------------------------------------------------------------------ H: the order, first look (greedy paths)
    md.append("## H. The canonical order, first look (greedy paths of the final configuration)\n")
    md.append("A true class missed by the greedy set is **skipped** if the greedy path emitted a higher class (so the "
              "class became unreachable), else **stopped** (EO_BEN came first). Of the skips, how many were caused by "
              "a false positive (the emitted higher class is not true).\n")
    md.append("| row | misses | skipped | of which by a false positive | stopped |")
    md.append("|---|---|---|---|---|")
    oo = {}
    for row, (y, s, z) in finals.items():
        g = z["greedy"].astype(bool)
        miss = y & ~g
        n_skip = n_stop = n_fp = 0
        per = np.zeros((19, 3), int)
        for i, c in zip(*np.nonzero(miss)):
            higher = np.flatnonzero(g[i, c + 1:]) + c + 1
            if len(higher):
                n_skip += 1
                per[c, 0] += 1
                if not y[i, higher[0]]:
                    n_fp += 1
                    per[c, 1] += 1
            else:
                n_stop += 1
                per[c, 2] += 1
        oo[row] = dict(misses=int(miss.sum()), skipped=n_skip, skipped_by_fp=n_fp, stopped=n_stop,
                       per_class={SHORT[c]: per[c].tolist() for c in range(19)})
        md.append(f"| {row} | {int(miss.sum())} | {n_skip} | {n_fp} | {n_stop} |")
    js["order_greedy"] = oo
    # residual of F1 against log frequency, by position
    md.append("\nPer-class F1@0.5 against log train frequency (least squares over the 19 classes), and the residual "
              "by position in the canonical order:\n")
    for row, (y, s, z) in finals.items():
        f1 = per_class(y, s)["f1"]
        X = np.c_[np.ones(19), np.log(f_tr)]
        b, *_ = np.linalg.lstsq(X, f1, rcond=None)
        res = f1 - X @ b
        pos = np.arange(19)
        rho = float(np.corrcoef(pos, res)[0, 1])
        # Spearman by ranks
        rk = lambda v: np.argsort(np.argsort(v))
        rs = float(np.corrcoef(rk(pos), rk(res))[0, 1])
        js["order_greedy"][row]["residual_vs_position"] = dict(slope_logf=float(b[1]), pearson=rho, spearman=rs,
                                                               residuals={SHORT[c]: float(res[c]) for c in range(19)})
        md.append(f"- {row}: F1 = {b[0]:.3f} + {b[1]:.3f} log f; residual against position: Pearson {rho:+.2f}, "
                  f"Spearman {rs:+.2f}. Residuals: " + ", ".join(f"{SHORT[c]} {100 * res[c]:+.1f}" for c in range(19)))
    md.append("")

    (a.out / "diag.json").write_text(json.dumps(js, indent=1) + "\n")
    (a.out / "diag.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
