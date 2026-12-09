#!/usr/bin/env python
"""Paper C flagship 2, test X1: does training on train patches carry the RL signal S1 found on val?
(docs/plans/paper_c_rl.md, "X1"; rule written before any number.)

O4b's final save decodes 4,000 of BEN v2's training patches (view 0, K = 8, fp32, the GTX Titan X) with every sample
kept, as S1 decoded val. Then S1's reward (eo/experiments/paper_c/rl_signal.py: the first-order change in macro F1 at the
group's vote's counts) and the measures the rule reads, on train and on val like for like (val's stored K = 64 decode in
8 disjoint groups of 8, each with its own vote as reference).

    # GPU (`.venv`, the GTX Titan X): the train decode
    python eo/experiments/paper_c/rl_train_signal.py decode --out <dir> [--limit N]
    # CPU (`.venv`): gates, measures and the rule
    python eo/experiments/paper_c/rl_train_signal.py read --train <dir> --val <S1's steps dir> --out <read.json>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))
sys.path.insert(0, str(REPO / "eo/experiments/bigearthnet"))
sys.path.insert(0, str(REPO / "eo/experiments/paper_c"))

import rl_signal as S  # noqa: E402

DRAW_SEED = 20261203
N_DRAW = 4000
K = 8
CKPT = "/data/enric/runs/pretrain/paper_c/a4bo4_s42_20261201_1430/checkpoint-3756"
CONFIG = "eo_ben/benv2_opt_d8"
BASE = "/data/enric/runs/pretrain/a4_ben/base/b10cltrxnct_ckpt2960"
CONDS = {"S2": 32, "S1S2": 16}          # condition -> batch (S1's memory at K = 64: 4 and 2 prompts)


# ============================================================================== decode (GPU)
def draw_positions(n_role: int) -> np.ndarray:
    return np.sort(np.random.default_rng(DRAW_SEED).permutation(n_role)[:N_DRAW])


def cmd_decode(a) -> int:
    import torch
    from benv2_opt_decode import decode_steps
    from eval_ben import refusal
    from eo.ben import labels as L
    from eo.data.ben_dataset import from_config
    from eo.eval import ben as E
    from eo.finetune.init import build_finetuned

    gpu = torch.cuda.get_device_name(0)
    if "TITAN V" in gpu:
        raise SystemExit("refusing the TITAN V (it stalls under load)")
    model, cfg = build_finetuned(a.config, a.checkpoint, device="cuda", overrides=[f"finetune.init_from={a.init_from}"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for cond in [c for c in a.conditions.split(",") if c]:
        npz = out / f"{cond}.npz"
        if npz.exists():
            print(f"[skip] {npz}", flush=True)
            continue
        ds = from_config(cfg, "train", condition=cond)
        if ds.V is not E.layout_of(model):
            raise SystemExit("layout mismatch")
        pos = draw_positions(len(ds))
        if a.limit:
            pos = pos[: a.limit]
        rows = ds.rows[pos]
        pp0 = ds.prompt_positions(int(pos[0]), cond)
        ppos = (lambda n: None) if pp0 is None else (lambda n: pp0.unsqueeze(0).expand(n, -1).contiguous().cuda())
        probe = torch.stack([ds.prompt(int(p), cond) for p in pos[:4]]).cuda()
        cc = E.cache_check(model, probe, autocast=None, position_ids=ppos(4))
        why = refusal(cc, E.CACHE_TOL["none"])
        if why:
            raise SystemExit(why)
        bs = CONDS[cond]
        t0 = time.time()
        acc = {}
        for b0 in range(0, len(pos), bs):
            bp = pos[b0:b0 + bs]
            prompts = torch.stack([ds.prompt(int(p), cond) for p in bp]).cuda()
            r = decode_steps(model, prompts, k_samples=K, seed=b0, autocast=None, position_ids=ppos(len(bp)))
            r.pop("probs")
            for k_, x in r.items():
                acc.setdefault(k_, []).append(x)
        res = {k_: np.concatenate(x) for k_, x in acc.items()}
        why = refusal(cc, E.CACHE_TOL["none"], res)
        if why:
            raise SystemExit(why)
        truth = np.stack([np.isin(np.arange(L.N_CLASSES), ds.classes(int(rw))) for rw in rows])
        np.savez_compressed(npz, rows=rows, pos=pos, truth=truth, **res)
        m = {"role": "train", "condition": cond, "n": int(len(rows)), "k": K, "draw_seed": DRAW_SEED,
             "marginal_macro_f1_at_0.5": E.f1_macro_tm(truth, res["marginal"] > 0.5)["macro_f1"],
             "cache_check": cc, "config": a.config, "checkpoint": a.checkpoint, "init_from": a.init_from, "gpu": gpu,
             "autocast": "none", "batch": bs, "seconds": round(time.time() - t0, 1), "limit": a.limit}
        (out / f"{cond}.json").write_text(json.dumps(m, indent=1) + "\n")
        print(f"train {cond}: macro-F1@0.5 {m['marginal_macro_f1_at_0.5']:.4f} ({m['seconds']} s)", flush=True)
    return 0


# ============================================================================== measures (CPU)
def group_measures(sets: np.ndarray, truth: np.ndarray, rare: np.ndarray, ref: np.ndarray | None = None) -> dict:
    """One group of 8 samples (N, 8, 19). Reference counts: the group's own vote, unless `ref` (N, 19 bool) is given."""
    N, k, C = sets.shape
    assert k == K, k
    hit, fa = S.ben_weights(truth, sets.mean(1) > 0.5 if ref is None else ref)
    R = S.ben_reward(sets, truth, hit, fa)                                  # (N, 8), points
    ar = np.arange(N)
    best = sets[ar, R.argmax(1)]
    vote = sets.mean(1) > 0.5
    f1 = lambda p: float(S.ben_f1(truth, p).mean())                         # noqa: E731
    m1 = float(np.mean([f1(sets[:, j]) for j in range(k)]))
    zero = (np.abs(R - R[:, :1]) <= 1e-12).all(1)
    between = float(R.mean(1).std())
    adv = R - (R.sum(1, keepdims=True) - R) / (k - 1)
    n_c = sets.sum(1)                                                       # (N, 19)
    contested = (n_c > 0) & (n_c < k)
    other = np.setdiff1d(np.arange(C), rare)
    rare_m = np.zeros(C, bool)
    rare_m[rare] = True
    t_rare, t_other = truth & rare_m[None, :], truth & ~rare_m[None, :]
    return {"z": float(zero.mean()), "b8": f1(best), "v8": f1(vote), "m1": m1,
            "G": f1(best) - f1(vote), "b8_minus_m1": f1(best) - m1,
            "within_over_between_sd": float(R.std(1).mean() / between) if between > 0 else float("nan"),
            "mean_abs_adv": float(np.abs(adv).mean()),
            "C_rare": float(contested[t_rare].mean()), "C_other": float(contested[t_other].mean()),
            "false_contested_per_patch": float((contested & ~truth).sum(1).mean()),
            "rare_true_pairs": int(t_rare.sum()), "vote_f1_per_class": S.ben_f1(truth, vote).tolist(),
            "_R": R, "_hit": hit, "_fa": fa}


def mean_measures(ms: list) -> dict:
    out = {}
    for key, v in ms[0].items():
        if key.startswith("_"):
            continue
        if isinstance(v, list):
            out[key] = np.mean([m[key] for m in ms], 0).tolist()
        elif isinstance(v, int):
            out[key] = int(np.sum([m[key] for m in ms]))
        else:
            out[key] = float(np.mean([m[key] for m in ms]))
    return out


def outcome(tr: dict, va: dict) -> dict:
    t1 = (tr["z"] <= va["z"] + 0.10) and (tr["G"] >= 0.5 * va["G"]) and (tr["C_rare"] >= 0.5 * va["C_rare"])
    t3 = (tr["z"] > 0.50) or (tr["G"] < 5.0)
    return {"T1_conditions": {"z": tr["z"] <= va["z"] + 0.10, "G": tr["G"] >= 0.5 * va["G"],
                              "C_rare": tr["C_rare"] >= 0.5 * va["C_rare"]},
            "T3_conditions": {"z_over_half": tr["z"] > 0.50, "G_under_5": tr["G"] < 5.0},
            "outcome": "T1" if t1 else ("T3" if t3 else "T2")}


FAVOUR = {"T1": 2, "T2": 1, "T3": 0}


def cmd_read(a) -> int:
    from eo.data.ben_dataset import load_index_v2
    rare = S.ben_rare()
    out = {"rule": "docs/plans/paper_c_rl.md, X1 (pre-registered 2026-12-03 17:53)", "rows": {}, "gates": []}
    idx = load_index_v2("/data/enric/data/geobench2/benv2/tok")       # the dataset's own index: roles, 19-bit masks
    lab19 = idx["labels19"].to_numpy(np.int64)
    for cond in ("S2", "S1S2"):
        zt = np.load(Path(a.train) / f"{cond}.npz")
        zv = np.load(Path(a.val) / f"{cond}.npz")
        gates = [S.ben_g0(zt)]
        gates[-1]["check"] = f"G0' {cond}: the train sets parse to the stored sample frequencies"
        rows = zt["rows"].astype(np.int64)
        # G6: the drawn training rows, labelled, none in val. Control: val's rows fail it.
        tr_rows = np.flatnonzero(idx["train"].to_numpy(bool))
        want = tr_rows[draw_positions(len(tr_rows))][: len(rows)]
        ok6 = bool(np.array_equal(rows, want) and idx["train"].to_numpy(bool)[rows].all()
                   and not idx["val"].to_numpy(bool)[rows].any() and (lab19[rows] >= 0).all())
        vrows = zv["rows"].astype(np.int64)
        ctl6 = not bool(idx["train"].to_numpy(bool)[vrows].all())
        gates.append(S.check(f"G6 {cond}: the decoded rows are the drawn training rows", ok6,
                             f"{len(rows)} rows, equal to the draw: {np.array_equal(rows, want)}; control (val's rows "
                             f"as training rows) refused: {ctl6}", ctl6))
        # G7: the stored truth equals the index's labels. Control: shifted by one row.
        bits = ((lab19[rows][:, None].astype(np.int64) >> np.arange(19)) & 1).astype(bool)
        bits_c = ((lab19[rows + 1][:, None].astype(np.int64) >> np.arange(19)) & 1).astype(bool)
        ok7 = bool(np.array_equal(bits, zt["truth"].astype(bool)))
        ctl7 = not np.array_equal(bits_c, zt["truth"].astype(bool))
        gates.append(S.check(f"G7 {cond}: the stored truth equals the index's labels", ok7,
                             f"equal: {ok7}; control (labels one row on) differs: {ctl7}", ctl7))
        tset, ttruth = S.ben_sets(zt["emitted"]), zt["truth"].astype(bool)
        vset, vtruth = S.ben_sets(zv["emitted"]), zv["truth"].astype(bool)
        # G8: with S1's reference (val's all-64 vote) this code reproduces S1's stored b8 and v8 (8-group means).
        ref64 = vset.mean(1) > 0.5
        s1 = json.loads((Path(a.s1_runs) / f"o4b_s42_{cond}.json").read_text())
        g8 = [group_measures(vset[:, 8 * g:8 * g + 8], vtruth, rare, ref=ref64) for g in range(8)]
        b8, v8 = np.mean([m["b8"] for m in g8]), np.mean([m["v8"] for m in g8])
        der = S.derange(len(vtruth))
        g8c = [group_measures(vset[:, 8 * g:8 * g + 8], vtruth[der], rare, ref=ref64) for g in range(2)]
        dc = abs(np.mean([m["b8"] for m in g8c]) - np.mean([m["b8"] for m in g8[:2]]))
        ok8 = abs(b8 - s1["b8"]["macro"]) <= 1e-9 and abs(v8 - s1["v8"]["macro"]) <= 1e-9
        gates.append(S.check(f"G8 {cond}: S1's b8 and v8 reproduced at S1's reference", ok8,
                             f"b8 {b8:.10f} vs {s1['b8']['macro']:.10f}; v8 {v8:.10f} vs {s1['v8']['macro']:.10f}; "
                             f"control (truth deranged) moves b8 by {dc:.2f}", bool(dc > 1.0)))
        # the measures, like for like
        mt = group_measures(tset, ttruth, rare)
        mv_list = [group_measures(vset[:, 8 * g:8 * g + 8], vtruth, rare) for g in range(8)]
        mv = mean_measures(mv_list)
        mtt = {k_: v for k_, v in mt.items() if not k_.startswith("_")}
        # beside: the reward's counts (train's advantages under three references)
        R_a = mt["_R"]
        adv = lambda R: (R - (R.sum(1, keepdims=True) - R) / (K - 1)).ravel()   # noqa: E731
        ref_b = np.zeros_like(ttruth)
        hit_b, fa_b = S.ben_weights(ttruth[:1000], tset[:1000].mean(1) > 0.5)
        R_b = S.ben_reward(tset, ttruth, hit_b, fa_b)
        hit_c, fa_c = S.ben_weights(vtruth, ref64)
        R_c = S.ben_reward(tset, ttruth, hit_c, fa_c)
        a_a = adv(R_a)
        counts = {"corr_adv_first1000": float(np.corrcoef(a_a, adv(R_b))[0, 1]),
                  "corr_adv_val64": float(np.corrcoef(a_a, adv(R_c))[0, 1]),
                  "hit_ratio_first1000": (hit_b / np.where(mt["_hit"] > 0, mt["_hit"], np.nan)).tolist(),
                  "hit_ratio_val64": (hit_c / np.where(mt["_hit"] > 0, mt["_hit"], np.nan)).tolist(),
                  "fa_ratio_val64": (fa_c / np.where(mt["_fa"] > 0, mt["_fa"], np.nan)).tolist(),
                  "note": "the first 1,000 drawn patches' vote is 4,000 / 1,000 times smaller in its counts, so its "
                          "weights are about 4x larger; the correlation, not the scale, is the measure"}
        del ref_b
        oc = outcome(mtt, mv)
        out["rows"][cond] = {"train": mtt, "val_like_for_like": mv, "val_S1_reference": {"b8": b8, "v8": v8},
                             "outcome": oc["outcome"], "conditions": oc, "counts_beside": counts,
                             "train_decode": json.loads((Path(a.train) / f"{cond}.json").read_text())}
        out["gates"] += gates
    rows = out["rows"]
    worst = min(rows, key=lambda c: FAVOUR[rows[c]["outcome"]])
    out["less_favourable_row"] = worst
    out["outcome"] = rows[worst]["outcome"]
    out["gates_pass"] = all(g["status"] == "PASS" for g in out["gates"])
    out["rare_classes"] = rare.tolist()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    brief = {c: {"outcome": r["outcome"], "z_train": round(r["train"]["z"], 4), "z_val": round(r["val_like_for_like"]["z"], 4),
                 "G_train": round(r["train"]["G"], 2), "G_val": round(r["val_like_for_like"]["G"], 2),
                 "C_rare_train": round(r["train"]["C_rare"], 3), "C_rare_val": round(r["val_like_for_like"]["C_rare"], 3)}
             for c, r in rows.items()}
    print(json.dumps({"outcome": out["outcome"], "less_favourable": worst, "gates_pass": out["gates_pass"], **brief},
                     indent=1), flush=True)
    return 0 if out["gates_pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode")
    d.add_argument("--config", default=CONFIG)
    d.add_argument("--checkpoint", default=CKPT)
    d.add_argument("--init-from", default=BASE)
    d.add_argument("--conditions", default="S2,S1S2")
    d.add_argument("--out", required=True)
    d.add_argument("--limit", type=int, default=None)
    r = sub.add_parser("read")
    r.add_argument("--train", required=True)
    r.add_argument("--val", default="/data/enric/reports/paper_c/step1/s1/ben_decodes/a4bo4_s42_20261201_1430/"
                                    "checkpoint-3756/steps")
    r.add_argument("--s1-runs", default="/data/enric/reports/paper_c/step1/s1/runs")
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    return {"decode": cmd_decode, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
