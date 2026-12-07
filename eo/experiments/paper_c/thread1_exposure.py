# eo/experiments/paper_c/thread1_exposure.py
"""Paper C, Thread 1, tests B and D (docs/plans/paper_c_thread1.md, "Tests run for this plan").

Test B (descriptive): each task's sequence length and labelled tokens in its specialist's format, each specialist's
exposure (epochs at its kept save x its training set), and the replay streams' lengths, all from the datasets' own
code (eo/data/seg_dataset.required_length, eo/data/temporal_dataset.sequence_length) and BEN v2's labels.

Test D (rule in the plan): with the mixture the plan proposes (16 micro-batches an update of about 16,728 tokens, one
stream each; 8 replay, half single-date and half multi-date; 8 for the tasks, sized so each task sees its specialist's
examples once over the run), how many single-date rows and multi-date locations M0, M1 and M1-K draw, against the
workstation's train shards (rule: no row or location drawn more than 4 times within one arm).

Also printed (the plan's argument for the loss normalisation): each stream's share of the gradient under HF's default,
where every labelled token of an update weighs the same, against one weight per micro-batch.

CPU only, `.venv`. Writes /data/enric/reports/paper_c/thread1/exposure/exposure.json.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from eo.data import seg_dataset as SD
from eo.data import temporal_dataset as TD

OUT = Path("/data/enric/reports/paper_c/thread1/exposure")
TM = Path("/data/enric/data/TerraMesh")
BEN = Path("/data/enric/data/geobench2/benv2/tok")

MB_TOKENS = 6 * 2788          # the temporal stage's micro-batch: 6 locations at four dates (16,728 tokens)
MB_PER_UPDATE = 16            # the base's update (total_batch_size 16)
REPLAY_MB = 8                 # half the micro-batches: replay
SINGLE_SCENES = 16            # Major TOM scenes a single-date micro-batch (temporal_dataset)
KITS = {"all": 0.5, "S2L2A": 1 / 6, "S1GRD": 1 / 6, "S2L2A+S1GRD": 1 / 6}
STATICS_DROP = 0.2
MAX_REPEATS = 4               # the rule (Muennighoff et al. 2023)

# Each specialist's exposure: (epochs at the kept save, examples an epoch). Sources in the plan's test B table.
SPECIALISTS = {
    "ben": (12, 20000),        # O4b, checkpoint-3756 = 12 x 313 steps of 64 (a4_ben_v2_optimize.md)
    "cloudsen12": (50, 4000),  # c12j196_s42 checkpoint-6250 = 50 x 125 steps of 32 (a2_segmentation.md, 7.0j3)
    "pastis7": (24, 1184),     # p7j196 s42 checkpoint-925 (25 epochs) and s43 checkpoint-851 (23): 37 steps of 32
    "kurosiwo": (27, 4000),    # ksg2_s42 checkpoint-3375 = 27 x 125 steps of 32 (a2_universal_map_tokenizer.md, G2)
}


def ben_lengths():
    idx = pd.read_parquet(BEN / "index.parquet")
    lab = np.load(BEN / "labels19.npy")
    k = lab[(idx["split"] == "train").to_numpy()].sum(1)
    # ben_dataset (date first): [BO_Date Y D EO_Date] + inputs (198 each) + BO_BEN c_1..c_k EO_BEN
    one, both = 4 + 198 + 2 + k, 4 + 2 * 198 + 2 + k
    # training draws {S1}, {S2}, {S1, S2} uniformly per example
    mean_len = (2 * one.mean() + both.mean()) / 3
    return {"train_patches": int(len(k)), "k_mean": float(k.mean()), "k_max": int(k.max()),
            "len_one_input_mean": float(one.mean()), "len_both_mean": float(both.mean()),
            "len_mean": float(mean_len), "len_max": int(both.max()), "padded_to": 421,
            "labelled_mean": float(k.mean() + 1)}


def map_lengths():
    arm = "b4375_224"
    return {
        "pastis7": SD.required_length("pastis", "p7", arm),
        "cloudsen12": SD.required_length("cloudsen12", "single", arm),
        "kurosiwo": SD.required_length("kurosiwo", "dem_s1x3", arm),
    }


def temporal_kits(n_dates=4):
    rows = {}
    for kit in KITS:
        for keep in (True, False):
            st = TD.STATICS_NC if keep else ()
            L = TD.sequence_length(n_dates, statics=st, kit=kit)
            rows[f"{kit}{'' if keep else ' (no DEM)'}"] = {"length": L, "per_mb": MB_TOKENS // L}
    return rows


def expected_locations_per_mb(n_dates=4):
    e = 0.0
    for kit, p in KITS.items():
        for keep, q in ((True, 1 - STATICS_DROP), (False, STATICS_DROP)):
            L = TD.sequence_length(n_dates, statics=(TD.STATICS_NC if keep else ()), kit=kit)
            e += p * q * (MB_TOKENS // L)
    return e


def expected_tokens_per_location(pool_n):
    """Mean length of one location's sequence under the kit draw, over a pool given as {n_dates: count}."""
    tot = sum(pool_n.values())
    e = 0.0
    for n, c in pool_n.items():
        for kit, p in KITS.items():
            for keep, q in ((True, 1 - STATICS_DROP), (False, STATICS_DROP)):
                e += (c / tot) * p * q * TD.sequence_length(n, statics=(TD.STATICS_NC if keep else ()), kit=kit)
    return e


def local_supply():
    meta = pd.read_parquet(TM / "train_meta/train_metadata.parquet", columns=["tar", "sample_id"])
    local = {f.replace(".json", "") + ".tar" for f in os.listdir(TM / "train_tok/done")}
    s = meta[meta.tar.str.startswith("ssl4eos12")].copy()
    s["local"] = s.tar.isin(local)
    s["loc"] = s.sample_id.str.rsplit("_", n=1).str[0]
    c = s[s.local].groupby("loc").size()
    mt = meta[meta.tar.str.startswith("majortom")]
    return {"shards_local": len(local), "majortom_rows_local": int(mt.tar.isin(local).sum()),
            "majortom_rows_all": int(len(mt)), "ssl_rows_local": int(s.local.sum()),
            "ssl_locations_all": int(s["loc"].nunique()),
            "ssl_locations_local_by_dates": {int(n): int((c == n).sum()) for n in (1, 2, 3, 4)}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ben = ben_lengths()
    maps = map_lengths()
    L = {"ben": ben["len_mean"], **maps}
    labelled = {"ben": ben["labelled_mean"], "cloudsen12": 197, "pastis7": 197, "kurosiwo": 197}

    # ---- test B: the specialists' exposure
    spec = {}
    for t, (ep, n) in SPECIALISTS.items():
        ex = ep * n
        spec[t] = {"epochs": ep, "examples_per_epoch": n, "examples": ex, "length": L[t],
                   "tokens": ex * L[t], "labelled_per_example": labelled[t], "labelled_tokens": ex * labelled[t]}
    kits4 = temporal_kits(4)
    e_loc4 = expected_locations_per_mb(4)

    # ---- the mixture: micro-batches each task needs to see its specialist's examples once (token-equal, bucketed)
    mb_task = {t: spec[t]["tokens"] / MB_TOKENS for t in spec}
    updates = sum(mb_task.values()) / (MB_PER_UPDATE - REPLAY_MB)
    per_update = {t: mb_task[t] / updates for t in mb_task}
    examples_per_mb = {t: MB_TOKENS / L[t] for t in L}

    # gradient shares: one weight per micro-batch, against HF's per-labelled-token default
    share_mb = {**{t: per_update[t] / MB_PER_UPDATE for t in per_update}, "replay": REPLAY_MB / MB_PER_UPDATE}
    lab_tok = {t: per_update[t] * examples_per_mb[t] * labelled[t] for t in per_update}
    lab_tok["replay"] = REPLAY_MB * MB_TOKENS * 0.97          # replay: every token labelled (less a little padding)
    tot = sum(lab_tok.values())
    share_tok = {t: v / tot for t, v in lab_tok.items()}

    # ---- test D: replay draws per arm
    sup = local_supply()
    pool_iii = {n: sup["ssl_locations_local_by_dates"][n] for n in (2, 3, 4)}
    n_iii = sum(pool_iii.values())
    tok_loc_iii = expected_tokens_per_location(pool_iii)
    tok_loc_4 = expected_tokens_per_location({4: 1})
    U = updates
    arms = {
        "M1": {"replay_mb": REPLAY_MB * U},
        "M0": {"replay_mb": MB_PER_UPDATE * U},
        "M1-K": {"replay_mb": REPLAY_MB * U + mb_task["kurosiwo"]},
    }
    for a, d in arms.items():
        single_mb = d["replay_mb"] / 2
        temp_mb = d["replay_mb"] / 2
        d["single_rows"] = single_mb * SINGLE_SCENES
        d["locations_4date"] = temp_mb * MB_TOKENS / tok_loc_4
        d["locations_iii"] = temp_mb * MB_TOKENS / tok_loc_iii
        d["repeats_i_single_local"] = d["single_rows"] / sup["majortom_rows_local"]
        d["repeats_ii_4date_local"] = d["locations_4date"] / sup["ssl_locations_local_by_dates"][4]
        d["repeats_iii_multidate_local"] = d["locations_iii"] / n_iii
        d["repeats_full_root_4date"] = d["locations_4date"] / sup["ssl_locations_all"]
        d["read"] = {"i": d["repeats_i_single_local"] <= MAX_REPEATS,
                     "ii": d["repeats_ii_4date_local"] <= MAX_REPEATS,
                     "iii": d["repeats_iii_multidate_local"] <= MAX_REPEATS}

    out = {"ben": ben, "map_lengths": maps, "specialists": spec, "temporal_kits_4dates": kits4,
           "expected_locations_per_temporal_mb": e_loc4, "mb_tokens": MB_TOKENS,
           "mixture": {"updates": U, "task_mb_total": mb_task, "task_mb_per_update": per_update,
                       "examples_per_mb": examples_per_mb, "tokens_per_update": MB_PER_UPDATE * MB_TOKENS,
                       "tokens_total": U * MB_PER_UPDATE * MB_TOKENS,
                       "grad_share_per_microbatch": share_mb, "grad_share_per_token_hf_default": share_tok},
           "local_supply": sup, "pool_iii": pool_iii, "tokens_per_location_iii": tok_loc_iii,
           "tokens_per_location_4date": tok_loc_4, "arms": arms, "rule_max_repeats": MAX_REPEATS}
    (OUT / "exposure.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
