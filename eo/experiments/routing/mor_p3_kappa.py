#!/usr/bin/env python
"""Paper C, MoR, image features: the frequency coupling over training. Design, rules and gates:
/data/enric/reports/paper_c/mor_router_inputs/notes/mor-features.md §R13 (amendment F-A9, 2026-12-21 19:49 CET),
fixed before any number of it. Runs in .venv (numpy only), on the CPU; no model is loaded.

kappa_s = Spearman(log f, the code's mean expected depth at save s) over E1 codes (F-A6's measure), for A42 and A43 at
the 10 saves 330-3300, from M-A1's fp32 E1 router captures. F-A9's rule decides whether the swap test (F-A7) runs
again at checkpoint-990: only if the coupling at 990 differs from the late window's.

    gates   GK0 (each capture is the run's, at its save, on E1's rows; control: rows rolled by one), GK1 (at 3300 the
            capture reproduces Tier X's kappa and D; control: one row off), GK2 (R42's random depths: no coupling)
    read    the rules and the descriptive reads -> kappa/read.json; table T26 (features/tables.md, after T25) and
            kappa/fig_kappa.png
    tables  T26 and the figure again, from the stored read.json

Outputs: /data/enric/reports/paper_c/mor_point2/features/kappa/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mor_p3_freq as FQ      # noqa: E402  F-A6: the E1 frame, E1 codes, log f, Spearman, its bootstrap, tables.md

OUT = FQ.FEAT / "kappa"
CAPS = Path("/data/enric/reports/paper_c/mor_meeting/captures")
MODS, A_, SEED = FQ.MODS, FQ.A_, FQ.SEED
SAVES = (330, 660, 990, 1320, 1650, 1980, 2310, 2640, 2970, 3300)
EARLY, LATE = (330, 660, 990), (1980, 2310, 2640, 2970, 3300)
SWAP_SAVE = 990
STATUS_T, CHANGE_T, SETTLE_T = 0.1, 0.1, 0.1
TOL_K, TOL_D, AGREE_D, CTRL_AGREE, R_NULL = 0.005, 1e-3, 0.999, 0.99, 0.05
N_BOOT = FQ.N_BOOT                                 # 2,000 code resamples, seed SEED: F-A6's kappa_ci
C1, C2, TX, TX2, GR = FQ.C1, FQ.C2, FQ.TX, FQ.TX2, FQ.GR


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def coupled_mods():
    rd = json.loads((FQ.OUT / "read.json").read_text())["per_modality"]
    cm = tuple(m for m, n in MODS.items() if rd[n]["coupled"] == 1)
    assert cm == (1, 2, 4, 6), cm
    return cm, rd


def capture(body, save):
    """M-A1's fp32 E1 capture at a save: its record, the expected depth D and the top-1 depth (4,416 x 989)."""
    d = CAPS / body / f"checkpoint-{save}" / "fp32"
    rj = json.loads((d / "router.json").read_text())
    z = np.load(d / "router.npz")
    lg = z["logits"].astype(np.float64)
    lg -= lg.max(-1, keepdims=True)
    p = np.exp(lg)
    p /= p.sum(-1, keepdims=True)
    D = p @ np.array([1.0, 2.0, 3.0])
    return rj, D, z["depth"], z["input_mod"]


def code_mean(V, fr, K):
    r, p, c = fr
    v = V[r, p].astype(np.float64)
    return np.bincount(c, weights=v, minlength=K) / np.maximum(np.bincount(c, minlength=K), 1)


def status(k):
    return 1 if k >= STATUS_T else (-1 if k <= -STATUS_T else 0)


# ================================================================================================= gates

def cmd_gates(a):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    off, K = FQ.vocab()
    _, lf = FQ.freqs()
    frame = FQ.e1_frame()
    e1c = FQ.e1_codes(frame, K)
    cm, rd = coupled_mods()
    r1 = np.load(FQ.READ1 / "e1_A42" / "checkpoint-3300" / "tokens_router.npz")
    im1 = r1["input_mod"]
    gk0, gk1 = {}, {}
    for b in A_:
        for s in SAVES:
            rj, D, top, im = capture(b, s)
            ok = (rj["run"] == b and int(rj["ckpt"]) == s and int(rj["rows"]) == 4416 and rj["precision"] == "fp32"
                  and "TITAN X" in rj["card"] and rj["tree"].endswith("tree_mxg") and rj["config"] == FQ.CONF[b]
                  and np.array_equal(im, im1))
            gk0[f"{b}|{s}"] = bool(ok)
            if s == 3300:
                X = np.load(FQ.OUT / f"x_{b}.npz")
                dev, agree, ctrl, kd = [], [], [], {}
                for m, fr in frame.items():
                    r, p, c = fr
                    dd = np.abs(D[r, p] - X["D_real"][r, p].astype(np.float64))
                    dev.append(float(dd.max()))
                    agree.append(dd <= TOL_D)
                    rr = (r - 1) % D.shape[0]
                    ctrl.append(np.abs(D[rr, p] - X["D_real"][r, p].astype(np.float64)) <= TOL_D)
                    codes = e1c[m][0]
                    k = FQ.spearman(lf[m][codes], code_mean(D, fr, K[m])[codes])
                    kd[MODS[m]] = {"capture": k, "tier_x": rd[MODS[m]][b]["k_real"],
                                   "abs_diff": abs(k - rd[MODS[m]][b]["k_real"])}
                ag, cg = float(np.concatenate(agree).mean()), float(np.concatenate(ctrl).mean())
                gk1[b] = {"kappa": kd, "D_max_abs_dev": max(dev), "D_agree": ag, "control_one_row_off_agree": cg,
                          "pass": bool(all(v["abs_diff"] <= TOL_K for v in kd.values()) and ag >= AGREE_D),
                          "control_fires": bool(cg < CTRL_AGREE)}
            say(b, s, "GK0", gk0[f"{b}|{s}"])
    ma1 = {b: json.loads((CAPS / "gates" / f"e1_{b}_fp32.json").read_text())["pass"] for b in A_}
    gk0_ctrl = bool(not np.array_equal(np.roll(im1, 1, 0), im1))
    rdep = np.load(FQ.READ1 / "e1_R42" / "checkpoint-3300" / "tokens_router.npz")["depth"]
    gk2 = {}
    for m, fr in frame.items():
        codes = e1c[m][0]
        k = FQ.spearman(lf[m][codes], code_mean(rdep, fr, K[m])[codes])
        gk2[MODS[m]] = {"kappa_top_R42": k, "pass": bool(abs(k) < R_NULL)}
    doc = {"rule": "mor-features.md §R13 (F-A9)", "ran": time.strftime("%Y-%m-%d %H:%M:%S"),
           "GK0": gk0, "GK0_ma1_gate": ma1, "GK0_control_rolled_differs": gk0_ctrl, "GK1": gk1, "GK2": gk2,
           "seconds": round(time.time() - t0, 1)}
    doc["all_pass"] = bool(all(gk0.values()) and all(ma1.values()) and gk0_ctrl
                           and all(v["pass"] and v["control_fires"] for v in gk1.values())
                           and all(v["pass"] for v in gk2.values()))
    (OUT / "gates.json").write_text(json.dumps(doc, indent=1) + "\n")
    say("gates", doc["all_pass"], {b: {k: v for k, v in gk1[b].items() if k != "kappa"} for b in A_},
        {n: round(v["kappa_top_R42"], 4) for n, v in gk2.items()})
    return 0 if doc["all_pass"] else 1


# ================================================================================================= read

def cmd_read(a):
    t0 = time.time()
    gt = json.loads((OUT / "gates.json").read_text())
    if not gt["all_pass"]:
        raise SystemExit("a gate fails: no read")
    off, K = FQ.vocab()
    _, lf = FQ.freqs()
    frame = FQ.e1_frame()
    e1c = FQ.e1_codes(frame, K)
    cm, _ = coupled_mods()
    draws = {}                                         # m -> the 2,000 code resamples (F-A6's kappa_ci sequence)
    for m in frame:
        n = len(e1c[m][0])
        rng = np.random.default_rng(SEED)
        draws[m] = [rng.integers(0, n, n) for _ in range(N_BOOT)]
    per = {MODS[m]: {b: {} for b in A_} for m in frame}
    edges, dbin = {}, {}                               # log f deciles over the frame's positions (for the figure)
    for m, fr in frame.items():
        x = lf[m][fr[2]]
        edges[m] = np.quantile(x, np.linspace(0, 1, 11))
        dbin[m] = np.clip(np.searchsorted(edges[m], x, side="right") - 1, 0, 9)
    Dc = {}                                            # (b, s, m) -> the E1 codes' mean D
    for b in A_:
        for s in SAVES:
            rj, D, top, _ = capture(b, s)
            for m, fr in frame.items():
                codes = e1c[m][0]
                y = lf[m][codes]
                dc = code_mean(D, fr, K[m])[codes]
                Dc[(b, s, m)] = dc
                r, p, c = fr
                kd = np.array([FQ.spearman(y[ix], dc[ix]) for ix in draws[m]])
                per[MODS[m]][b][s] = {"kappa": FQ.spearman(y, dc), "kappa_draws": kd,
                                      "kappa_top": FQ.spearman(y, code_mean(top, fr, K[m])[codes]),
                                      "mean_D": float(D[r, p].mean()), "mean_top": float(top[r, p].mean()),
                                      "share_top": np.bincount(top[r, p] - 1, minlength=3).tolist(),
                                      "dec": (np.bincount(dbin[m], weights=D[r, p], minlength=10)
                                              / np.maximum(np.bincount(dbin[m], minlength=10), 1)).tolist()}
            say(b, s, {MODS[m]: round(per[MODS[m]][b][s]["kappa"], 3) for m in frame})
    res = {}
    for m in frame:
        n = MODS[m]
        codes = e1c[m][0]
        row = {"coupled": bool(m in cm), "n_e1_codes": int(len(codes)), "by_seed": {},
               "deciles": {"edges": edges[m].tolist(), "n": np.bincount(dbin[m], minlength=10).tolist(),
                           "mean_D": {f"{b}|{s}": per[n][b][s]["dec"] for b in A_ for s in SAVES}}}
        for b in A_:
            P = per[n][b]
            late_d = np.mean([P[s]["kappa_draws"] for s in LATE], 0)
            k_late = float(np.mean([P[s]["kappa"] for s in LATE]))
            k_early = float(np.mean([P[s]["kappa"] for s in EARLY]))
            seed = {"kappa_late": k_late, "kappa_early": k_early, "status_late": status(k_late), "saves": {}}
            for s in SAVES:
                e = P[s]
                dlt = e["kappa_draws"] - late_d
                seed["saves"][str(s)] = {
                    "kappa": e["kappa"], "kappa_ci": [float(np.percentile(e["kappa_draws"], q)) for q in (2.5, 97.5)],
                    "delta": e["kappa"] - k_late, "delta_ci": [float(np.percentile(dlt, q)) for q in (2.5, 97.5)],
                    "status": status(e["kappa"]), "kappa_top": e["kappa_top"], "mean_D": e["mean_D"],
                    "mean_top": e["mean_top"], "share_top": e["share_top"],
                    "table_rho_to_3300": FQ.spearman(Dc[(b, s, m)], Dc[(b, 3300, m)], floor=False)}
            row["by_seed"][b] = seed
        for s in SAVES:
            row.setdefault("seeds_agree", {})[str(s)] = FQ.spearman(Dc[("A42", s, m)], Dc[("A43", s, m)], floor=False)
        # the rules
        ch = {}
        for s in SAVES:
            es = [row["by_seed"][b]["saves"][str(s)] for b in A_]
            big = all(abs(e["delta"]) >= CHANGE_T and (e["delta_ci"][0] > 0 or e["delta_ci"][1] < 0) for e in es)
            same = np.sign(es[0]["delta"]) == np.sign(es[1]["delta"]) != 0
            st = all(e["status"] != row["by_seed"][b]["status_late"] for e, b in zip(es, A_))
            ch[str(s)] = bool((big and same) or st)
        row["changed_at"] = ch
        settled = [s for s in SAVES if all(abs(row["by_seed"][b]["saves"][str(t)]["kappa"]
                                               - row["by_seed"][b]["kappa_late"]) <= SETTLE_T
                                           for b in A_ for t in SAVES if t >= s)]
        row["onset"] = int(min(settled)) if settled else None
        row["link_changes"] = bool(any(ch[str(s)] for s in EARLY))
        row["changed_at_swap_save"] = ch[str(SWAP_SAVE)]
        res[n] = row
    swap = any(res[MODS[m]]["changed_at_swap_save"] for m in cm)
    doc = {"rule": "mor-features.md §R13 (F-A9)", "ran": time.strftime("%Y-%m-%d %H:%M:%S"), "saves": list(SAVES),
           "early": list(EARLY), "late": list(LATE), "per_modality": res,
           "link_changes_in": [MODS[m] for m in cm if res[MODS[m]]["link_changes"]],
           "changed_at_990_in": [MODS[m] for m in cm if res[MODS[m]]["changed_at_swap_save"]],
           "swap_at_990": bool(swap), "gates": {"gates": gt["all_pass"]}, "seconds": round(time.time() - t0, 1)}
    (OUT / "read.json").write_text(json.dumps(doc, indent=1) + "\n")
    tables(doc)
    figure(doc)
    say("read done; swap at 990:", swap, "; link changes in", doc["link_changes_in"])
    return 0


def cmd_tables(a):
    doc = json.loads((OUT / "read.json").read_text())
    tables(doc)
    figure(doc)
    return 0


def tables(doc):
    P = doc["per_modality"]
    order = [MODS[m] for m in (1, 2, 4, 6, 3, 5)]
    S = doc["saves"]
    L = ["### T26. The frequency coupling over training (F-A9): κ = Spearman(log f, the code's mean expected depth) over "
         "E1 codes at each saved checkpoint, from M-A1's fp32 E1 captures; late = the mean over 1980–3300; * changed "
         "against late on both seeds (F-A9's rule)", "",
         "| modality | seed | " + " | ".join(str(s) for s in S) + " | early | late | settled from |",
         "|---|---|" + "---|" * len(S) + "---|---|---|"]
    for n in order:
        r = P[n]
        tag = "" if r["coupled"] else " (not coupled)"
        for b in A_:
            sd = r["by_seed"][b]
            cells = [f"{sd['saves'][str(s)]['kappa']:+.2f}{'*' if r['changed_at'][str(s)] else ''}" for s in S]
            L.append(f"| {n}{tag} | {b} | " + " | ".join(cells)
                     + f" | {sd['kappa_early']:+.2f} | {sd['kappa_late']:+.2f} | {r['onset'] if r['onset'] else '–'} |")
    L += ["", "Descriptive: the code table's stability (Spearman over E1 codes of the code's mean depth at the save "
          "with its mean depth at 3300; A42 / A43), the two seeds' agreement (A42 against A43 at the same save), and "
          "the mean expected depth (A42 / A43).", "",
          "| modality | stability 330 | 990 | 1980 | 2970 | seeds agree 330 | 990 | 1980 | 3300 | mean depth 330 | "
          "990 | 3300 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in order:
        r = P[n]
        st = lambda s: " / ".join(f"{r['by_seed'][b]['saves'][str(s)]['table_rho_to_3300']:+.2f}" for b in A_)  # noqa
        md = lambda s: " / ".join(f"{r['by_seed'][b]['saves'][str(s)]['mean_D']:.2f}" for b in A_)            # noqa
        L.append(f"| {n} | {st(330)} | {st(990)} | {st(1980)} | {st(2970)} | "
                 + " | ".join(f"{r['seeds_agree'][str(s)]:+.2f}" for s in (330, 990, 1980, 3300))
                 + f" | {md(330)} | {md(990)} | {md(3300)} |")
    L += ["", f"The link changes over training (changed at a save of 330–990) in: "
          f"{', '.join(doc['link_changes_in']) or 'none'}. Changed at 990: {', '.join(doc['changed_at_990_in']) or 'none'}"
          f"; so the swap test {'runs again at 990' if doc['swap_at_990'] else 'does not run again'} (F-A9). Gates: "
          + "; ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in doc["gates"].items()) + "."]
    text = "\n".join(L) + "\n"
    (OUT / "tables_kappa.md").write_text(text)
    FQ.put_section("\n### T26.", text)


def figure(doc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = doc["per_modality"]
    order = [MODS[m] for m in (1, 2, 4, 6, 3, 5)]
    S = np.array(doc["saves"])
    fig, ax = plt.subplots(2, 6, figsize=(19, 7.1), sharex=True)
    for j, n in enumerate(order):
        r = P[n]
        a0, a1 = ax[0, j], ax[1, j]
        for a_ in (a0, a1):
            a_.axvspan(330, 990, color=GR, alpha=0.18, lw=0)
            a_.axvspan(1980, 3300, color=GR, alpha=0.32, lw=0)
        for b, col in zip(A_, (C1, C2)):
            sd = r["by_seed"][b]["saves"]
            k = np.array([sd[str(s)]["kappa"] for s in S])
            lo = np.array([sd[str(s)]["kappa_ci"][0] for s in S])
            hi = np.array([sd[str(s)]["kappa_ci"][1] for s in S])
            a0.fill_between(S, lo, hi, color=col, alpha=0.18, lw=0)
            a0.plot(S, k, "-o", color=col, lw=2, ms=3.5, label=b)
            a1.plot(S, [sd[str(s)]["table_rho_to_3300"] for s in S], "-o", color=col, lw=2, ms=3.5,
                    label=f"{b}: code table vs its 3300 table")
        a1.plot(S, [r["seeds_agree"][str(s)] for s in S], "--", color=TX2, lw=1.5, label="A42 vs A43 at the save")
        a0.axhline(0.1, color=TX2, lw=1, ls=":")
        a0.axhline(0, color=GR, lw=1)
        a0.set_title(f"{n}{'' if r['coupled'] else ' (not coupled)'}", fontsize=11, color=TX, loc="left")
        a1.set_xlabel("checkpoint (updates)", fontsize=9, color=TX2)
        a1.set_ylim(-0.45, 1.02)
        if j == 0:
            a0.set_ylabel("κ = Spearman(log f, code depth)", fontsize=9, color=TX2)
            a1.set_ylabel("Spearman over E1 codes", fontsize=9, color=TX2)
            a0.legend(frameon=False, fontsize=9)
        for a_ in (a0, a1):
            for s_ in ("top", "right"):
                a_.spines[s_].set_visible(False)
            a_.tick_params(colors=TX2, labelsize=8)
    fig.suptitle("The frequency coupling over training (F-A9): κ at the 10 saves, and the per-code depth table's "
                 "stability (shaded: B0's early and late windows)", fontsize=12.5, color=TX, x=0.01, ha="left")
    h, lab = ax[1, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(OUT / "fig_kappa.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gates", "read", "tables"):
        sp.add_parser(name)
    a = ap.parse_args()
    return {"gates": cmd_gates, "read": cmd_read, "tables": cmd_tables}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
