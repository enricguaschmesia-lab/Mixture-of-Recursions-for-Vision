#!/usr/bin/env python
"""A2 Step 7.0j's read (docs/plans/a2_segmentation.md, Step 7, "7.0j, a 196-token map with E784's codebook size, on
PASTIS-7"; the rule pre-registered 2026-11-28 before any of its numbers). `.venv`, CPU; 7.0e-7.0g's functions and
decoded maps.

    python eo/experiments/segmentation/step70j_read.py --cell <S196 run> --stack <S196's S8x8 votes name> [--out <dir>]

  validity  7.0e's items for S196 (training, the plateau record, Z8 by the precision rule, Z9, B1's base); its decoded K8
            plain vote equals the scorer's matrices; 7.0f's for its stack (the true b4375_224 tokens of every
            orientation, brought back, within 0.005 of k = 0's; the stack's own K8 plain level with S196's K8 maps);
  measures  K8 plain, K8 corrected (alpha cross-fitted, 7.0e test 2), the stack (TTA-64 corrected, 7.0f); each a paired
            difference over fold 4's patches (7.0c's bootstrap) called by B1's 1.2 bar (step70k_read.call);
  (i)       S196 - B1 (25.73 / 29.88 / 35.38);
  (ii)      S196 - E784 seed 42 (32.58 / 35.22 / 40.51);
  (iii)     the pattern, decided at K8 plain (pattern()): explains the gap / part of it / none of it (and whether a small
            codebook hurts) / more than the gap; robust iff K8 corrected and the stack give the same label;
  beside    the ceilings (the frozen record), per class and the three class groups, shares written per group, the
            held-out map CE curve and plateau, generation seconds, E784's five-seed K8 means and seed 43's stack.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import step70_read as S70                           # noqa: E402
import step70e_read as RD                           # noqa: E402
import step70f_read as F                            # noqa: E402
import step70k_read as K                            # noqa: E402
from step52_read import IGNORE                      # noqa: E402
from step53_verdict import iou_per_class, miou      # noqa: E402

OUT = Path("/data/enric/reports/a2_seg/step70j")
ARM = "b4375_224"
TRUTH = "tta_truth_b4375"
B1_K8_VOTES = "b1_k8"
B1_TTA = F.B1_TTA                                    # p7etta_20261127_004451
E784_RUN = F.E784_RUN                                # p7e784_s42_20261127_004451
E784_K8_VOTES = f"{E784_RUN}_k8"
E784_STACK = "p7fstack_20261127_080904"
E784_S43_STACK = "p7gstack_20261127_133608"
E784_FIVE = {"k8_plain_mean": 32.73, "k8_plain_sd": 0.49, "k8_corrected_mean": 35.47}   # 7.0i's read
N_FULL = 482
MEASURES = ("k8_plain", "k8_corrected", "stack")


# ---------------------------------------------------------------- the rules (pure; the gate tests them)
def pattern(i_call: str, ii_call: str) -> str:
    """Rule (iii): what S196 against B1 (i) and against E784 (ii), each 'gains' / 'level' / 'costs', means."""
    if "hole" in (i_call, ii_call):
        return "hole"
    if i_call == "gains":
        return {"level": "the codebook explains the gap", "costs": "the codebook explains part of it",
                "gains": "more than the gap: at 4,375 codes, 196 tokens beat 784"}[ii_call]
    if i_call == "level":
        return "the codebook explains none of it"
    return "the codebook explains none of it: a small codebook hurts at 196 tokens"


def labels_for_measures(calls: dict) -> dict:
    """{measure: label} and the call: the K8 plain label stands; robust iff the other two measures agree with it."""
    lab = {m: pattern(calls[m]["i"], calls[m]["ii"]) for m in MEASURES}
    robust = lab["k8_corrected"] == lab["k8_plain"] and lab["stack"] == lab["k8_plain"]
    return {"by_measure": lab, "call": lab["k8_plain"], "robust": bool(robust)}


# ---------------------------------------------------------------- the read
def prefix(ref: np.ndarray, n: int) -> Optional[np.ndarray]:
    """A reference's per-patch matrices cut to the first n patches (a smoke's --limit takes the first views)."""
    return ref if len(ref) == n else (ref[:n] if n < len(ref) else None)


def pair_or_none(x, y):
    return None if x is None or y is None or len(x) != len(y) else S70.pair(x, y)


def stack_of(name: str, prior: dict, n: Optional[int] = None) -> dict:
    """A rotation run's TTA-64 corrected (cross-fitted) and its own K8 plain; the first n patches when given."""
    maps, vj, meta = RD.load_maps(name)
    fn, ids = RD.tta_stacks(maps, vj, "tta64")
    sids = ids["sample_id"] if n is None else ids["sample_id"][:n]
    fk8, _ = RD.tta_stacks(maps, vj, "k8")
    labels = RD.labels_for(sids)
    return {"arm": meta["arm"], "sids": [str(s) for s in sids],
            "stack": RD.test2_of(None, prior, stacks=(fn, {"sample_id": list(sids)})),
            "k8_plain": RD.cms_of(fk8, len(sids), labels)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, help="S196's run id")
    ap.add_argument("--stack", required=True, help="S196's S8x8 votes name under step70e/votes/")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--e784-run", default=E784_RUN, help="the E784 cell compared in (ii) (7.0j2: seed 43's)")
    ap.add_argument("--e784-stack", default=E784_STACK, help="that E784 run's stack votes name")
    a = ap.parse_args()
    e784_run, e784_k8_votes, e784_stack = a.e784_run, f"{a.e784_run}_k8", a.e784_stack
    prior = json.loads(RD.PRIOR.read_text())
    ig = IGNORE[RD.TASK]
    res = {"rule": "A2 plan, Step 7, 7.0j (pre-registered 2026-11-28)", "cell": a.cell, "stack": a.stack, "arm": ARM,
           "e784_ref": {"run": e784_run, "k8_votes": e784_k8_votes, "stack": e784_stack}}
    why = []
    # ---- S196's cell
    s_k8, prec = None, None
    try:
        R = S70.read_run(a.cell, RD.GEN)
        prec, w = K.validity(R)
        w += K.lineage(a.cell, None, K.B1_BASE_SHA)
        why += [f"S196: {x}" for x in w]
        s_k8 = S70.cm_of(RD.GEN / (a.cell if prec == "bf16" else a.cell + "_fp32") / "full_k8")
        res["s196"] = {"precision": prec, "selected": R["selected"], "plateau": R.get("plateau_stop"),
                       "z9": R.get("z9"), "selected_step": R.get("selected_step"), "selected_ce": R.get("selected_ce"),
                       "curve_eval": R["curve"]["eval"], "k8_seconds": R[prec].get("k8_seconds")}
        if prec != "bf16":
            why.append("S196's Z8 fails at bf16: its corrected K8 and stack (decoded from bf16 maps) are not read")
    except (FileNotFoundError, KeyError, RuntimeError, json.JSONDecodeError) as e:
        why.append(f"S196 records: {type(e).__name__}: {e}")
    n = len(s_k8) if s_k8 is not None else None
    if n is not None and n != N_FULL:
        why.append(f"S196's K8 covers {n} patches, not {N_FULL} (a smoke)")
    # ---- K8 plain
    b1_k8 = np.load(K.gen_dir(K.B1_RUN) / "full_k8" / "per_patch_cm.npy") if prec != "fp32" else K.cm(K.B1_RUN, "fp32")
    e784_k8 = np.load(RD.GEN / e784_run / "full_k8" / "per_patch_cm.npy")      # E784 reads at bf16 (7.0e)
    if s_k8 is not None:
        b1_k8, e784_k8 = prefix(b1_k8, n), prefix(e784_k8, n)
    # ---- K8 corrected
    s_votes = f"{a.cell}_k8"
    s_t2 = b1_t2 = e_t2 = None
    try:
        s_t2 = RD.test2_of(s_votes, prior)
        if not RD.stored_plain_equal(s_votes, RD.GEN / a.cell / "full_k8", s_t2):
            why.append("S196's decoded K8 plain vote differs from the scorer's matrices")
        nn = len(s_t2["_sids"])
        sl = lambda t: {"_cf": t["_cf"][:nn], "_cms": {k: v[:nn] for k, v in t["_cms"].items()}}  # noqa: E731
        b1_t2, e_t2 = RD.test2_of(B1_K8_VOTES, prior), RD.test2_of(e784_k8_votes, prior)
        if nn != N_FULL:   # a smoke: the references' cross-fit is the full fold's, cut to the prefix (beside only)
            b1_t2, e_t2 = sl(b1_t2), sl(e_t2)
    except (FileNotFoundError, KeyError, RuntimeError, json.JSONDecodeError) as e:
        why.append(f"S196's decoded K8 votes: {type(e).__name__}: {e}")
    # ---- the stack
    st = b1s = es = None
    try:
        st = stack_of(a.stack, prior)
        if st["arm"] != ARM:
            raise RuntimeError(f"{a.stack} is arm {st['arm']}, not {ARM}")
        ns = len(st["sids"])
        b1s, es = stack_of(B1_TTA, prior, ns), stack_of(e784_stack, prior, ns)
        for nm, o in (("B1's T8x8", b1s), ("E784's S8x8", es)):
            if o["sids"] != st["sids"]:
                raise RuntimeError(f"{nm} does not hold S196's stack's patches in order")
        own = pair_or_none(st["k8_plain"], s_k8)
        res["stack_k8_vs_s196_k8"] = own
        if own is None:
            why.append(f"the stack covers {ns} patches, S196's K8 {n}")
        elif K.call(own) != "level":
            why.append(f"the stack's own K8 is not level with S196's K8: {own['delta']:+.2f}")
        if ns != N_FULL:
            why.append(f"the stack covers {ns} patches, not {N_FULL} (a smoke)")
    except (FileNotFoundError, KeyError, RuntimeError, json.JSONDecodeError) as e:
        why.append(f"the stack: {type(e).__name__}: {e}")
    try:
        ceil = F.truth_ceilings(TRUTH)
        res["truth_ceiling_by_k"] = ceil
        if any(abs(v - ceil[0]) > 0.005 for v in ceil.values()):
            why.append(f"the true {ARM} tokens by orientation {ceil} are not all within 0.005 of k = 0's")
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
        why.append(f"the true {ARM} tokens by orientation: {type(e).__name__}: {e}")
    res["valid"], res["why"] = not why, why
    # ---- the pairs and calls
    X = {"k8_plain": (s_k8, b1_k8, e784_k8),
         "k8_corrected": tuple(t["_cf"] if t else None for t in (s_t2, b1_t2, e_t2)),
         "stack": tuple(o["stack"]["_cf"] if o else None for o in (st, b1s, es))}
    pairs, calls = {}, {}
    for m, (s, b, e) in X.items():
        pi, pii = pair_or_none(s, b), pair_or_none(s, e)
        pairs[m] = {"i_s196_minus_b1": pi, "ii_s196_minus_e784": pii}
        calls[m] = {"i": K.call(pi), "ii": K.call(pii)}
    res["pairs"], res["calls"] = pairs, calls
    lab = labels_for_measures(calls)
    res["pattern"] = lab
    res["verdict"] = lab["call"] if res["valid"] else "not read"
    res["alphas"] = {"s196_k8": s_t2.get("chosen") if s_t2 and "chosen" in s_t2 else None,
                     "s196_stack": st["stack"]["chosen"] if st else None}
    # ---- beside
    try:
        from eo.maps import frozen
        rec = frozen.record(ARM)
        res["ceilings"] = {"b4375_224": rec["ceilings"], "passes": rec.get("passes"),
                           "aligned": frozen.record("aligned")["ceilings"], "c4375_224": frozen.record("c4375_224")["ceilings"]}
    except (FileNotFoundError, KeyError) as e:
        res["ceilings"] = f"{type(e).__name__}: {e}"
    from eo.maps import palette as P
    names = P.TASKS[RD.TASK].class_names
    share = prior["share"]
    order = sorted([c for c in range(len(names)) if c != ig], key=lambda c: -share[names[c]])
    groups = {"5 most common": order[:5], "7 middle": order[5:12], "7 rarest": order[12:]}
    tabs = {"S196 K8": X["k8_plain"][0], "B1 K8": X["k8_plain"][1], "E784 K8": X["k8_plain"][2],
            "S196 stack": X["stack"][0], "B1 TTA-64 corrected": X["stack"][1], "E784 stack": X["stack"][2]}
    pc = {k: iou_per_class(v.sum(0), ig) * 100 for k, v in tabs.items() if v is not None}
    res["per_class"] = [{"class": names[i], "train_share": share[names[i]], **{k: float(v[i]) for k, v in pc.items()}}
                        for i in order]
    res["groups"] = {g: {k: float(np.nanmean(v[idx])) for k, v in pc.items()} for g, idx in groups.items()}
    wr = {}
    for k, v in tabs.items():
        if v is None:
            continue
        tot = v.sum((0, 1)).astype(float)                       # predicted pixels per class (rows: truth, cols: pred)
        tot[ig] = 0
        wr[k] = {g: float(tot[idx].sum() / tot.sum()) for g, idx in groups.items()}
    if s_k8 is not None:
        tt = s_k8.sum((0, 2)).astype(float)
        tt[ig] = 0
        wr["fold 4 truth"] = {g: float(tt[idx].sum() / tt.sum()) for g, idx in groups.items()}
    res["written_share"] = wr
    res["e784_five_seed"] = E784_FIVE
    try:
        res["e784_s43_stack"] = stack_of(E784_S43_STACK, prior)["stack"]["cross_fit"]["x"]
    except (FileNotFoundError, KeyError, RuntimeError) as e:
        res["e784_s43_stack"] = f"{type(e).__name__}: {e}"
    try:
        srec = json.loads((RD.GEN / a.stack / "full_k8" / "record.json").read_text())
        res["stack_seconds"] = srec.get("seconds")
    except (FileNotFoundError, json.JSONDecodeError):
        res["stack_seconds"] = None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=float))
    f = lambda p: f"{p['delta']:+.2f} [{p['lo95']:+.2f}, {p['hi95']:+.2f}]" if p and "delta" in p else str(p)   # noqa: E731
    L = ["# A2 Step 7.0j read: a 196-token map with 4,375 codes (S196) on PASTIS-7", "",
         f"- S196 {a.cell}, stack {a.stack}; E784 reference {e784_run}, stack {e784_stack}",
         f"- valid {res['valid']} {why}", "",
         "| measure | S196 | B1 | E784 | (i) S196 - B1 | call | (ii) S196 - E784 | call | label |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m in MEASURES:
        pi, pii = pairs[m]["i_s196_minus_b1"], pairs[m]["ii_s196_minus_e784"]
        sx = f"{pi['x']:.2f}" if pi else "-"
        L.append(f"| {m} | {sx} | {pi['y']:.2f} | {pii['y']:.2f} | {f(pi)} | {calls[m]['i']} | {f(pii)} | {calls[m]['ii']} | "
                 f"{lab['by_measure'][m]} |" if pi and pii else f"| {m} | hole | | | | | | | |")
    L += ["", f"- **verdict (K8 plain):** {res['verdict']}; robust across the three measures: {lab['robust']}",
          f"- alphas: {res['alphas']}", f"- true-token ceilings by orientation: {res.get('truth_ceiling_by_k')}",
          f"- ceilings: {res['ceilings']}", "", "| group | " + " | ".join(pc) + " |", "|---|" + "---|" * len(pc)]
    for g in groups:
        L.append(f"| {g} | " + " | ".join(f"{res['groups'][g][k]:.1f}" for k in pc) + " |")
    L += ["", "| written share | " + " | ".join(groups) + " |", "|---|---|---|---|"]
    for k, v in wr.items():
        L.append(f"| {k} | " + " | ".join(f"{v[g] * 100:.1f}%" for g in groups) + " |")
    (out / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
