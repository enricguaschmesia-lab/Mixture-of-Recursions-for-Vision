# eo/experiments/paper_c/thread1_cost_read.py
"""Paper C, Thread 1, test C's read (docs/plans/paper_c_thread1.md, "Test C"): from the micro-batch costs that
thread1_cost.py measured on a workstation card, the A100 cost of one update of each arm at each token table, H (the
plan's training at 161,665 ids, from the arm list fixed in the plan before this was run), the saving s x H, and the
pre-registered rule's recommendation on decision 10.

Anchor: the temporal pilot's update (8 single-date micro-batches of 16 scenes and 8 four-date micro-batches, 81,296 ids)
took 6.51 s on an A100 (a1_nc_stage.md, N3). The card's time for the same update gives the A100/card factor; every other
update's A100 time is that factor times the card's time. Each micro-batch's time is its tokens times the card's
per-token time for its kind at that table (attention is a small part on the TITAN V at fp16: a four-date token costs
6% more than a single-date one).

The mixture is test B's (exposure.json): 16 micro-batches an update; M1 has 4 single-date, 4 four-date and 8 task
micro-batches (BEN, CloudSen12, PASTIS-7 and KuroSiwo in proportion to their exposure); M0 has 8 and 8 of replay; M1-K
has KuroSiwo's share as replay. Every arm runs test B's number of updates.

CPU only. Writes /data/enric/reports/paper_c/thread1/cost/read_<card>.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path("/data/enric/reports/paper_c/thread1")
VOCABS = (81296, 85680, 161665)
PILOT_A100_S = 6.51                      # a1_nc_stage.md, N3 (16 micro-batches, 81,296 ids)
SINGLE_MB_TOKENS = 16 * 990              # 16 Major TOM scenes of 990 tokens
TASK_KIND = {"ben": "ben", "cloudsen12": "map396", "pastis7": "p7", "kurosiwo": "ks"}

# The arm list fixed in the plan at 18:27 on 3 Dec, before this script was run. A100-hours per LoRA run at 161,665
# ids where measured: PASTIS-7 0.72 (a2_segmentation.md, 7.0j's cell), CloudSen12 2.1 (c12j196_s42), KuroSiwo 2.2
# (ksg2_s42); BEN 2.2 at 81,296 (a4_ben_v2_optimize.md, O4b), scaled by the card's BEN table factor. KuroSiwo's 10%
# and 1% label runs are estimates (0.5 and 0.3).
LORA_161 = {"pastis7": 0.72, "cloudsen12": 2.1, "kurosiwo": 2.2}
BEN_81 = 2.2
KS_CURVE = {"100": 2.2, "10": 0.5, "1": 0.3}


def mean_temporal_mb_tokens(mb_tokens: int) -> float:
    """E[tokens] of a four-date micro-batch under the kit draw (temporal_dataset: floor(mb / L) sequences of L)."""
    from eo.data import temporal_dataset as TD
    kits = {"all": 0.5, "S2L2A": 1 / 6, "S1GRD": 1 / 6, "S2L2A+S1GRD": 1 / 6}
    e = 0.0
    for kit, p in kits.items():
        for keep, q in ((True, 0.8), (False, 0.2)):
            L = TD.sequence_length(4, statics=(TD.STATICS_NC if keep else ()), kit=kit)
            e += p * q * (mb_tokens // L) * L
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default="titanv_fp16", help="which cost file: titanv_fp16 (primary) or titanx_fp32")
    a = ap.parse_args()
    cost = json.loads((ROOT / f"cost/cost_{a.card}.json").read_text())
    expo = json.loads((ROOT / "exposure/exposure.json").read_text())
    mb_tokens = expo["mb_tokens"]
    U = expo["mixture"]["updates"]
    per_update = expo["mixture"]["task_mb_per_update"]
    t_mb = mean_temporal_mb_tokens(mb_tokens)

    def us(kind, vocab, variant="full"):
        r = [x for x in cost["rows"] if x["kind"] == kind and x["vocab"] == vocab and x["variant"] == variant]
        assert len(r) == 1, (kind, vocab, variant)
        return r[0]["us_per_token"] * 1e-6

    def opt_s(vocab):
        return cost["optimizer"][str(vocab)]["ms_optimizer_step"] * 1e-3

    def update_s(vocab, n_single, n_temporal, tasks, task_variant="full"):
        t = n_single * SINGLE_MB_TOKENS * us("single", vocab) + n_temporal * t_mb * us("temporal", vocab)
        for task, n in tasks.items():
            t += n * mb_tokens * us(TASK_KIND[task], vocab, task_variant)
        return t + opt_s(vocab)

    pilot_card = update_s(81296, 8, 8, {})
    factor = PILOT_A100_S / pilot_card
    arms = {
        "M0": (8, 8, {}),
        "M1": (4, 4, dict(per_update)),
        "M1-K": (4 + per_update["kurosiwo"] / 2, 4 + per_update["kurosiwo"] / 2,
                 {k: v for k, v in per_update.items() if k != "kurosiwo"}),
    }
    upd = {}
    for name, (ns, nt, tasks) in arms.items():
        upd[name] = {str(v): factor * update_s(v, ns, nt, tasks) for v in VOCABS}
        upd[name + " (head at labelled positions)"] = {
            str(v): factor * update_s(v, ns, nt, tasks, "labelled") for v in VOCABS} if tasks else None
    m1 = upd["M1"]
    s = 1 - m1["85680"] / m1["161665"]
    s_lab = 1 - upd["M1 (head at labelled positions)"]["85680"] / upd["M1 (head at labelled positions)"]["161665"]
    arm_h = {k: {v: t * U / 3600 for v, t in d.items()} for k, d in upd.items() if d}

    # H at 161,665 ids, the arm list fixed in the plan
    ben_factor = us("ben", 161665) / us("ben", 81296)
    m = {k: arm_h[k]["161665"] for k in ("M0", "M1", "M1-K")}
    maps1 = sum(LORA_161.values())                                 # one seed of the three map LoRAs
    items = {
        "S screening, 3 seeds of the map tasks": 3 * maps1,
        "M0, M1, M1-K": m["M0"] + m["M1"] + m["M1-K"],
        "C1.3, one adjustment as a full M1": m["M1"],
        "M1+L, 4 tasks x 3 seeds": 3 * (maps1 + BEN_81 * ben_factor),
        "KuroSiwo curve, 3 fractions x 2 bases x 3 seeds": 2 * 3 * sum(KS_CURVE.values()),
        "S final, 2 more seeds of the map tasks": 2 * maps1,
        "M1 final, 4 more full-stage seeds": 4 * m["M1"],
    }
    H = sum(items.values())
    cond = 2 * (maps1 + BEN_81 * ben_factor)
    saving, saving_c = s * H, s * (H + cond)
    verdict = lambda x: "(b) compact first" if x >= 20 else ("(a) keep the table" if x < 10 else
                                                            "(a), with the measured cost written beside it")
    out = {"card": cost["device"], "precision": cost["precision"], "factor_a100_over_card": factor,
           "pilot_update_card_s": pilot_card, "temporal_mb_tokens_mean": t_mb, "updates_per_arm": U,
           "a100_s_per_update": upd, "a100_hours_per_arm": arm_h, "s": s, "s_head_at_labelled_positions": s_lab,
           "ben_table_factor_161_over_81": ben_factor, "H_items": items, "H": H, "saving": saving,
           "verdict": verdict(saving), "conditional_M1L_final": cond, "saving_with_conditional": saving_c,
           "verdict_with_conditional": verdict(saving_c)}
    path = ROOT / f"cost/read_{a.card}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
