#!/usr/bin/env python
"""A2 Step 7.0l's read (docs/plans/a2_segmentation.md, Step 7, "7.0l, does the temporal pilot add anything?"; the rule
pre-registered 2026-11-29 before any of its numbers). `.venv`, CPU; 7.0e-7.0k's functions and decoded maps.

    python eo/experiments/segmentation/step70l_read.py --sd196 <run s42> <run s43> --sd-stacks <stack s42> <stack s43>
        --lo-sd <run> --lo-tp <run> [--out DIR] [--smoke --limit-tag _lim8]

  arms      S196 (the pilot's base; 7.0j's two seeds) and SD196 (A2's single-date base; this step's two seeds), both
            eo_seg/s70j_b4375 by 7.0j's recipe, read at one precision (bf16 when all four pass Z8 at bf16)
  M         K8 plain, K8 corrected (alpha cross-fitted, 7.0e test 2), the stack (TTA-64 corrected): per seed S196 - SD196
            called by B1's 1.2 bar; two-seed means S196 - SD196 (one patch resample shared by the four runs) called by
            the 1.0 bar. Primary: the two-seed means at K8 plain -> adds value / no measurable value / costs
  T1        shuffled_dates: each arm's two-seed mean drop (full - control), and S196's drop - SD196's
  T2        shuffled_order: robustness = SD196's drop - S196's drop (positive: the pilot's models lose less)
  T3        the packed subset (dates 0, 2, 4, 6): (S196 - SD196) packed - (S196 - SD196) full = SD196's drop - S196's
  T4        few labels (255 patches, seed 42): the pilot's run - the single-date base's at K8 plain, B1's 1.2 bar
  T5        K8 plain from checkpoint-185 (epoch 5): S196 - SD196 on two-seed means
  T6        zero-shot (step70l_zeroshot.py's zeroshot.json): H(pilot) - H(single-date), >= 0.02 nats with lo > 0
  beside    per-seed values, the held-out map CE curves, the plateau epochs, generation seconds, T4's difference against
            seed 42's full-data difference, A1's TerraMesh readings (cited)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import step70_read as S70                           # noqa: E402
import step70e_read as RD                           # noqa: E402
import step70f_read as F                            # noqa: E402
import step70j_read as J                            # noqa: E402
import step70k_read as K                            # noqa: E402
from step52_read import IGNORE                      # noqa: E402
from step53_verdict import miou                     # noqa: E402

OUT = Path("/data/enric/reports/a2_seg/step70l")
ZEROSHOT = OUT / "zeroshot" / "zeroshot.json"
ARM = "b4375_224"
SEEDS = (42, 43)
S196 = {42: "p7j196_s42_20261128_141935", 43: "p7j196_s43_20261128_165455"}
S196_STACKS = {42: "p7jstack_20261128_141935", 43: "p7jstack_20261128_165455"}
B1_SHA, A2_SHA = K.B1_BASE_SHA, K.A2_BASE_SHA
BAR_MEAN, BAR_ONE = 1.0, K.BAR                       # 2 x 0.49 x sqrt(1/2 + 1/2) = 0.98; B1's 1.2
MEASURES = ("k8_plain", "k8_corrected", "stack")
LINES = {"shuffled_dates": ("shuffled_dates_k8", "shuffled_dates", "eo_seg/s70j_b4375", "selected"),
         "shuffled_order": ("shuffled_order_k8", "shuffled_order", "eo_seg/s70j_b4375", "selected"),
         "packed": ("packed0246_k8", "full", "eo_seg/s70l_b4375_p0246", "selected"),
         "early": ("ck185_k8", "full", "eo_seg/s70j_b4375", "checkpoint-185")}
N_FULL = 482
MEANING = {"gains": "the pilot adds value on PASTIS-7", "level": "no measurable value on PASTIS-7's fine-tune",
           "costs": "the pilot costs on PASTIS-7", "hole": "not read (a hole)"}
TERRAMESH = ("A1 N4 (the pilot's own readings on TerraMesh, cited): the 18 subset-history tasks 0.44-0.83 nats below "
             "their baselines; the left-out season 0.58-0.92 below the base's best; forgetting +0.0034 overall")


# ---------------------------------------------------------------- the rules (pure; the gate tests them)
def call_bar(p: Optional[dict], bar: float) -> str:
    """'gains' / 'costs' / 'level' for one paired difference at a bar; 'hole' without one."""
    if p is None or "delta" not in p:
        return "hole"
    if p["delta"] >= bar and p["lo95"] > 0:
        return "gains"
    if p["delta"] <= -bar and p["hi95"] < 0:
        return "costs"
    return "level"


def _f(c: np.ndarray) -> float:
    return float(miou(c.sum(0), IGNORE[RD.TASK]))


def _same(arrs: List[np.ndarray]) -> None:
    for x in arrs[1:]:
        if x.shape != arrs[0].shape:
            raise RuntimeError(f"shapes {arrs[0].shape} {x.shape}")


def _boot(fn, n: int) -> np.ndarray:
    rng = np.random.default_rng(S70.BOOT_SEED)
    idx = rng.integers(0, n, size=(S70.N_BOOT, n))
    return np.array([fn(i) for i in idx]) * 100


def _out(point: float, d: np.ndarray, **kw) -> dict:
    return {**kw, "delta": point, "lo95": float(np.percentile(d, 2.5)), "hi95": float(np.percentile(d, 97.5)),
            "share_positive": float((d > 0).mean())}


def pair_means(xs: List[np.ndarray], ys: List[np.ndarray]) -> dict:
    """mean_s mIoU(xs[s]) - mean_s mIoU(ys[s]) in points; one patch index draw per resample shared by every run."""
    _same(list(xs) + list(ys))
    mx, my = np.mean([_f(x) for x in xs]) * 100, np.mean([_f(y) for y in ys]) * 100
    d = _boot(lambda i: np.mean([_f(x[i]) for x in xs]) - np.mean([_f(y[i]) for y in ys]), xs[0].shape[0])
    return _out(float(mx - my), d, x=float(mx), y=float(my))


def drops_means(a_full: List[np.ndarray], a_ctl: List[np.ndarray], b_full: List[np.ndarray],
                b_ctl: List[np.ndarray]) -> dict:
    """(mean_s a's drop) - (mean_s b's drop), drop = full - control, one patch draw per resample shared by all."""
    _same(list(a_full) + list(a_ctl) + list(b_full) + list(b_ctl))
    da = lambda i=slice(None): np.mean([_f(f[i]) - _f(c[i]) for f, c in zip(a_full, a_ctl)])    # noqa: E731
    db = lambda i=slice(None): np.mean([_f(f[i]) - _f(c[i]) for f, c in zip(b_full, b_ctl)])    # noqa: E731
    d = _boot(lambda i: da(i) - db(i), a_full[0].shape[0])
    return _out(float((da() - db()) * 100), d, a_drop=float(da() * 100), b_drop=float(db() * 100))


def primary_label(calls: Dict[str, str]) -> dict:
    """M's call: the two-seed K8 plain call's meaning; robust iff K8 corrected and the stack give the same call."""
    c = calls["k8_plain"]
    return {"call": c, "meaning": MEANING[c],
            "robust": bool(calls["k8_corrected"] == c and calls["stack"] == c),
            "by_measure": dict(calls)}


# ---------------------------------------------------------------- the records
def gen_dir(run: str, prec: str, tag: str = "") -> Path:
    return RD.GEN / (run + tag + ("_fp32" if prec == "fp32" else ""))


def read_model(run: str, base_sha: str) -> dict:
    """7.0e's validity for one run (training, plateau, Z8 by the precision rule, Z9) and its base."""
    try:
        R = S70.read_run(run, RD.GEN)
    except (FileNotFoundError, KeyError, RuntimeError, json.JSONDecodeError) as e:
        return {"run": run, "valid": False, "why": [f"records: {type(e).__name__}: {e}"]}
    prec, why = K.validity(R)
    why += K.lineage(run, None, base_sha)
    sel = R.get("selected")
    return {"run": run, "valid": not why, "why": why, "precision": prec, "selected": sel,
            "selected_step": R.get("selected_step"), "selected_ce": R.get("selected_ce"),
            "plateau": R.get("plateau_stop"), "z9": R.get("z9"), "curve_eval": R["curve"]["eval"],
            "k8_seconds": R[prec].get("k8_seconds"),
            "k8": float(R[prec]["k8"]["mIoU"]) * 100 if R[prec].get("k8") else None}


def line_cm(m: dict, line: str, prec: str, tag: str, n_want: Optional[int]) -> np.ndarray:
    """A control line's per-patch matrices, after checking its record names the right variant, config and save."""
    sub, variant, config, ck = LINES[line]
    d = gen_dir(m["run"], prec, tag) / sub
    rec = json.loads((d / "record.json").read_text())
    want_ck = m["selected"]["checkpoint"] if ck == "selected" else ck
    bad = []
    if rec.get("variant") != variant:
        bad.append(f"variant {rec.get('variant')}")
    if rec.get("config") != config:
        bad.append(f"config {rec.get('config')}")
    if not str(rec.get("checkpoint", "")).endswith("/" + str(want_ck)):
        bad.append(f"checkpoint {rec.get('checkpoint')}")
    if rec.get("k") != 8 or rec.get("precision") != prec or abs(rec.get("temperature", 0) - 1.0) > 1e-9 or rec.get("seed") != 0:
        bad.append(f"k {rec.get('k')} precision {rec.get('precision')} T {rec.get('temperature')} seed {rec.get('seed')}")
    if bad:
        raise RuntimeError(f"{d}: " + "; ".join(bad))
    x = S70.cm_of(d)
    if n_want is not None and len(x) != n_want:
        raise RuntimeError(f"{d}: {len(x)} patches, not {n_want}")
    return x


def cut(x: Optional[np.ndarray], n: Optional[int]) -> Optional[np.ndarray]:
    return None if x is None else (x if n is None or len(x) == n else J.prefix(x, n))


def safe(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except (FileNotFoundError, KeyError, RuntimeError, ValueError, json.JSONDecodeError) as e:
        return {"hole": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sd196", nargs="+", required=True, help="SD196's runs, seed 42 then seed 43")
    ap.add_argument("--sd-stacks", nargs="+", required=True, help="SD196's stack votes names, seed 42 then seed 43")
    ap.add_argument("--lo-sd", default=None, help="T4: the single-date base's 255-patch run")
    ap.add_argument("--lo-tp", default=None, help="T4: the pilot's 255-patch run")
    ap.add_argument("--zeroshot", default=str(ZEROSHOT))
    ap.add_argument("--limit-tag", default="", help="the smoke: S196's new lines under <run><tag>")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    seeds = SEEDS[: len(a.sd196)]
    prior = json.loads(RD.PRIOR.read_text())
    res = {"rule": "A2 plan, Step 7, 7.0l (pre-registered 2026-11-29)", "smoke": a.smoke,
           "s196": {s: S196[s] for s in seeds}, "sd196": dict(zip(seeds, a.sd196)),
           "sd_stacks": dict(zip(seeds, a.sd_stacks)), "s196_stacks": {s: S196_STACKS[s] for s in seeds},
           "bars": {"two_seed_means": BAR_MEAN, "one_seed": BAR_ONE}}
    why = []
    # ---- the four models
    M = {("S196", s): read_model(S196[s], B1_SHA) for s in seeds}
    M.update({("SD196", s): read_model(r, A2_SHA) for s, r in zip(seeds, a.sd196)})
    for (arm, s), m in M.items():
        why += [f"{arm} s{s}: {w}" for w in m["why"]]
    precs = {m.get("precision") for m in M.values()}
    P = "bf16" if precs == {"bf16"} else "fp32"
    res["precision"] = P
    res["models"] = {f"{arm}_s{s}": {k: v for k, v in m.items() if k != "curve_eval"} for (arm, s), m in M.items()}
    # ---- K8 plain (the cells' own maps)
    k8 = {}
    for key, m in M.items():
        try:
            k8[key] = S70.cm_of(gen_dir(m["run"], P) / "full_k8")
        except FileNotFoundError as e:
            why.append(f"{key[0]} s{key[1]}: K8 at {P}: {e}")
    n = min((len(x) for x in k8.values()), default=None) if a.smoke else N_FULL
    for key, x in list(k8.items()):
        if len(x) != n:
            if a.smoke:
                k8[key] = cut(x, n)
            else:
                why.append(f"{key[0]} s{key[1]}: K8 covers {len(x)} patches, not {N_FULL}")
    res["n_patches"] = n
    # ---- K8 corrected (decoded bf16 votes) and the stacks
    t2, st = {}, {}
    if P == "bf16":
        for key, m in M.items():
            try:
                t = RD.test2_of(f"{m['run']}_k8", prior)
                if key[0] == "SD196" and not RD.stored_plain_equal(f"{m['run']}_k8", gen_dir(m["run"], P) / "full_k8", t):
                    why.append(f"SD196 s{key[1]}: its decoded K8 plain vote differs from the scorer's matrices")
                t2[key] = t
            except (FileNotFoundError, KeyError, RuntimeError, json.JSONDecodeError) as e:
                why.append(f"{key[0]} s{key[1]}: decoded K8 votes: {type(e).__name__}: {e}")
        stacks = {("SD196", s): r for s, r in zip(seeds, a.sd_stacks)}      # SD196's first: a smoke's are short
        stacks.update({("S196", s): S196_STACKS[s] for s in seeds})
        sids = None
        for key, name in stacks.items():
            try:
                o = J.stack_of(name, prior, None if sids is None or not a.smoke else len(sids))
                if o["arm"] != ARM:
                    raise RuntimeError(f"{name} is arm {o['arm']}, not {ARM}")
                sids = sids or o["sids"]
                if o["sids"] != sids:
                    raise RuntimeError(f"{name} does not hold the other stacks' patches in order")
                own = J.pair_or_none(o["k8_plain"], k8.get(key))
                o["own_k8_vs_cell"] = own
                if key[0] == "SD196" and (own is None or K.call(own) != "level"):
                    why.append(f"SD196 s{key[1]}'s stack's own K8 is not level with its cell's K8: {own}")
                st[key] = o
            except (FileNotFoundError, KeyError, RuntimeError, json.JSONDecodeError) as e:
                why.append(f"stack {name}: {type(e).__name__}: {e}")
        try:
            ceil = F.truth_ceilings(J.TRUTH)
            res["truth_ceiling_by_k"] = ceil
            if any(abs(v - ceil[0]) > 0.005 for v in ceil.values()):
                why.append(f"the true {ARM} tokens by orientation {ceil} are not all within 0.005 of k = 0's")
        except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
            why.append(f"the true {ARM} tokens by orientation: {type(e).__name__}: {e}")
    else:
        why.append(f"a model fails Z8 at bf16 ({precs}): K8 corrected and the stack (decoded from bf16 maps) are not read")
    res["valid"], res["why"] = not why, why
    # ---- M
    def arr(measure, key):
        if measure == "k8_plain":
            return k8.get(key)
        if measure == "k8_corrected":
            return cut(t2[key]["_cf"], n) if key in t2 else None
        return st[key]["stack"]["_cf"] if key in st else None
    per_seed, means, mcalls = {}, {}, {}
    for msr in MEASURES:
        per_seed[msr] = {}
        for s in seeds:
            x, y = arr(msr, ("S196", s)), arr(msr, ("SD196", s))
            p = J.pair_or_none(x, y)
            per_seed[msr][s] = {"pair": p, "call": call_bar(p, BAR_ONE)}
        xs, ys = [arr(msr, ("S196", s)) for s in seeds], [arr(msr, ("SD196", s)) for s in seeds]
        p = None if any(v is None for v in xs + ys) else safe(pair_means, xs, ys)
        means[msr] = p
        mcalls[msr] = call_bar(p, BAR_MEAN)
    res["M"] = {"per_seed": per_seed, "two_seed_means": means, "calls": mcalls, "primary": primary_label(mcalls)}
    res["verdict"] = res["M"]["primary"]["meaning"] if res["valid"] else "not read"
    # ---- the control lines (T1-T3, T5)
    L, lwhy = {}, []
    for key, m in M.items():
        tag = a.limit_tag if key[0] == "S196" else ""
        for line in LINES:
            try:
                L[(key, line)] = cut(line_cm(m, line, P, tag, None if a.smoke else N_FULL), n)
            except (FileNotFoundError, KeyError, RuntimeError, json.JSONDecodeError) as e:
                lwhy.append(f"{key[0]} s{key[1]} {line}: {type(e).__name__}: {e}")
    res["lines_why"] = lwhy

    def lists(arm, line):
        out = [L.get(((arm, s), line)) if line != "full" else k8.get((arm, s)) for s in seeds]
        return None if any(v is None for v in out) else out
    T = {}
    sf, df = lists("S196", "full"), lists("SD196", "full")
    for line, tname in (("shuffled_dates", "T1"), ("shuffled_order", "T2"), ("packed", "T3")):
        sc, dc = lists("S196", line), lists("SD196", line)
        if None in (sf, df, sc, dc):
            T[tname] = {"hole": f"maps missing for {line}"}
            continue
        drop_s, drop_d = safe(pair_means, sf, sc), safe(pair_means, df, dc)
        if tname == "T1":
            stat = safe(drops_means, sf, sc, df, dc)               # S196's drop - SD196's
            T[tname] = {"statistic": "S196's drop - SD196's (drop = full - shuffled_dates)", "value": stat,
                        "call": call_bar(stat, BAR_MEAN), "drop_s196": drop_s, "drop_sd196": drop_d}
        else:
            stat = safe(drops_means, df, dc, sf, sc)               # SD196's drop - S196's
            T[tname] = {"statistic": f"SD196's drop - S196's (drop = full - {line})", "value": stat,
                        "call": call_bar(stat, BAR_MEAN), "drop_s196": drop_s, "drop_sd196": drop_d,
                        "meaning_if_gains": {"T2": "temporal pretraining buys robustness to the order of the dates",
                                             "T3": "the pilot helps more when the dates are irregular"}[tname]}
            if tname == "T3":
                T[tname]["arms_on_packed"] = safe(pair_means, sc, dc)
    se, de = lists("S196", "early"), lists("SD196", "early")
    if None in (se, de):
        T["T5"] = {"hole": "checkpoint-185 maps missing"}
    else:
        p = safe(pair_means, se, de)
        T["T5"] = {"statistic": "S196 - SD196 at checkpoint-185, K8 plain, two-seed means", "value": p,
                   "call": call_bar(p, BAR_MEAN), "meaning_if_gains": "the pilot speeds up the fine-tune"}
    # ---- T4, few labels
    if a.lo_sd and a.lo_tp:
        lo = {"tp": read_model(a.lo_tp, B1_SHA), "sd": read_model(a.lo_sd, A2_SHA)}
        for k, m in lo.items():
            cfgf = K.RUNS / m["run"] / "finetune_config.yaml"
            if cfgf.is_file() and "in_pinned: false" not in cfgf.read_text():
                m["valid"] = False
                m["why"].append("finetune_config.yaml does not hold seg.in_pinned: false")
        p4 = None
        if lo["tp"]["valid"] and lo["sd"]["valid"]:
            pc = "bf16" if lo["tp"]["precision"] == lo["sd"]["precision"] == "bf16" else "fp32"
            try:
                xt, xs_ = S70.cm_of(gen_dir(a.lo_tp, pc) / "full_k8"), S70.cm_of(gen_dir(a.lo_sd, pc) / "full_k8")
                p4 = S70.pair(xt, xs_)
                beside = None
                if P == pc and ("S196", 42) in k8 and ("SD196", 42) in k8 and len(xt) == len(k8[("S196", 42)]):
                    beside = K.pair_of_drops(xt, xs_, k8[("S196", 42)], k8[("SD196", 42)])
                T["T4"] = {"statistic": "pilot-255 - single-date-255 at K8 plain, seed 42", "value": p4,
                           "call": call_bar(p4, BAR_ONE), "precision": pc,
                           "beside_minus_full_data_difference_s42": beside,
                           "meaning_if_gains": "the pilot adds value with few labels"}
            except (FileNotFoundError, RuntimeError) as e:
                T["T4"] = {"hole": f"{type(e).__name__}: {e}"}
        else:
            T["T4"] = {"hole": "a 255-patch run is not valid", "why": {k: m["why"] for k, m in lo.items()}}
        res["T4_models"] = {k: {kk: vv for kk, vv in m.items() if kk != "curve_eval"} for k, m in lo.items()}
        res["T4_curves"] = {k: m.get("curve_eval") for k, m in lo.items()}
    else:
        T["T4"] = {"hole": "the 255-patch runs were not given"}
    # ---- T6, zero-shot
    zf = Path(a.zeroshot)
    if zf.is_file():
        z = json.loads(zf.read_text())
        ok = all(z.get(b, {}).get("date0_identity_ok") for b in ("single", "pilot")) and not z.get("shift_labels")
        T["T6"] = {**z.get("T6", {"hole": "no T6 block"}), "valid": bool(ok), "views": z.get("views"),
                   "per_base": {b: {k: z[b][k] for k in ("H", "ce_full_by_date", "ce_alone_by_date",
                                                         "shuffled_dates_minus_full", "shuffled_order_minus_full")}
                                for b in ("single", "pilot") if b in z}}
        if not ok:
            T["T6"]["why"] = "the date-0 identity failed, or the file is the gate's broken control"
    else:
        T["T6"] = {"hole": f"{zf} missing (T6 not run yet)"}
    res["T"] = T
    res["terramesh"] = TERRAMESH
    res["curves"] = {f"{arm}_s{s}": m.get("curve_eval") for (arm, s), m in M.items()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "read.md").write_text(render(res, seeds))
    print((out / "read.md").read_text())


def fmt(p: Optional[dict]) -> str:
    if not p or "delta" not in p:
        return "hole" if not p else f"hole ({p.get('hole', '')[:60]})"
    return f"{p['delta']:+.2f} [{p['lo95']:+.2f}, {p['hi95']:+.2f}]"


def render(res: dict, seeds) -> str:
    L = [f"# A2 Step 7.0l's read{' (SMOKE)' if res['smoke'] else ''}", "",
         f"- valid: **{res['valid']}**; precision {res['precision']}; patches {res.get('n_patches')}"]
    L += [f"  - {w}" for w in res["why"]]
    L += ["", f"**Verdict (M, two-seed means at K8 plain, bar {BAR_MEAN}): {res['verdict']}** "
          f"(robust across measures: {res['M']['primary']['robust']})", "",
          "| measure | S196 (pilot) mean | SD196 (single-date) mean | S196 − SD196 | call | per seed (s42; s43) |",
          "|---|---|---|---|---|---|"]
    for m in MEASURES:
        p = res["M"]["two_seed_means"][m]
        ps = "; ".join(f"{fmt(res['M']['per_seed'][m][s]['pair'])} {res['M']['per_seed'][m][s]['call']}" for s in seeds)
        x = f"{p['x']:.2f}" if p and "x" in p else "hole"
        y = f"{p['y']:.2f}" if p and "y" in p else "hole"
        L.append(f"| {m} | {x} | {y} | {fmt(p)} | {res['M']['calls'][m]} | {ps} |")
    L += ["", "| test | statistic | value | call |", "|---|---|---|---|"]
    for t in ("T1", "T2", "T3", "T4", "T5"):
        o = res["T"].get(t, {})
        L.append(f"| {t} | {o.get('statistic', '')} | {fmt(o.get('value')) if 'value' in o else 'hole: ' + str(o.get('hole', ''))[:80]} | {o.get('call', 'hole')} |")
    t6 = res["T"].get("T6", {})
    if "H_pilot_minus_H_single" in t6:
        h = t6["H_pilot_minus_H_single"]
        L.append(f"| T6 | H(pilot) − H(single-date), nats | {h['mean']:+.4f} [{h['lo95']:+.4f}, {h['hi95']:+.4f}] | {t6.get('call')} (valid {t6.get('valid')}) |")
    else:
        L.append(f"| T6 | zero-shot history gain | hole: {t6.get('hole', '')} | hole |")
    L += [""]
    for t in ("T1", "T2", "T3"):
        o = res["T"].get(t, {})
        if "drop_s196" in o:
            L.append(f"- {t} drops (two-seed means): S196 {fmt(o['drop_s196'])}, SD196 {fmt(o['drop_sd196'])}")
    if "arms_on_packed" in res["T"].get("T3", {}):
        L.append(f"- T3 beside: S196 − SD196 on the packed input {fmt(res['T']['T3']['arms_on_packed'])}")
    if res["T"].get("T4", {}).get("beside_minus_full_data_difference_s42"):
        L.append(f"- T4 beside: (pilot − single-date) at 255 patches − the same at 1,200 (seed 42) "
                 f"{fmt(res['T']['T4']['beside_minus_full_data_difference_s42'])}")
    if res.get("lines_why"):
        L += ["", "Lines missing or refused:"] + [f"- {w}" for w in res["lines_why"]]
    L += ["", f"- {res['terramesh']}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
