# eo/experiments/routing/mx_p1_partitions.py
"""MoR on the task mixture, P1 (docs/plans/mor_task_mixture.md, "P1"; rule written there before any number).

Arm A's balancing term is computed per forward, i.e. per micro-batch, over every position (padding included):
balancing = sum_d P_d * 3 * load_d. With one-hot routing it is 3 * sum_d load_d^2, 1.0 exactly at equal load. In the cell
every micro-batch held all modalities; in Thread 1's mixture each micro-batch holds one stream. P1 asks, per micro-batch
kind, how close to equal load the router can get with every class at ONE depth (a per-class table, what B0 found the
router to be). A class is the label-frame class of a position (the token it predicts, t + 1): an image modality (S1GRD
and S1RTC pooled as S1), Date, BEN labels, the stream's map; "delim" where that token is BO/EO (modality id 0, attended)
or the position is the last; "pad" where it is padding. The micro-batches are the specialists' own examples, built by
each dataset's own code from each specialist's config, packed as Thread 1's design packs them (maps: fixed length;
BEN: one condition a micro-batch, padded to its longest; replay: the temporal stage's own micro-batches).

Measure, per sampled micro-batch: the best whole-class assignment's largest |load_d - 1/3| (dev) and its 3*sum load^2.
Rule (fixed in the plan before any number): if any stream's best whole-class assignment leaves a depth's load more than
0.1 from 1/3 (the cell's worst is 0.082), per-stream balancing forces splits the cell did not have; P2 then reads whether
they ring. Read on the median micro-batch of each kind; the max is reported beside it.

Beside it (description): (b) one table shared by every stream (a class at one depth wherever it occurs), the best
worst-stream dev over the mean compositions; (c) the share of an update's micro-batches whose kind fails the rule, at the
plan's mixture (3,300 updates; task micro-batch totals from Thread 1's test B); (d) the update-level load (M8's variant,
balancing over the whole update): the update's token-weighted composition, classes pooled by modality across streams (each
stream's map its own class), best whole-class dev exactly; and with every (kind, class) its own class, a greedy (LPT)
assignment, an upper bound on the best dev.

Controls: the cell's own micro-batches (4 rows of arm_a10crb3trnc_random at max_length 1048) must read below 0.1 (the
rule reproduces the cell); a synthetic one-class micro-batch must read 2/3 and a synthetic three-equal-class one 0.

CPU, `.venv`, TERRAMESH_TRAIN_TOK_ROOT set to the workstation's train root copy. Writes /data/enric/reports/mor_mix/p1/.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

OUT = Path("/data/enric/reports/mor_mix/p1")
NAMES = {1: "S2L2A", 2: "S1", 3: "S1", 4: "DEM", 5: "NDVI", 6: "LULC", 7: "Coords", 8: "BEN", 9: "Date", 10: "MAP"}
CFGS = {"replay": "eo_terramesh/arm_b10cltrxnct_vanilla", "ben": "eo_ben/benv2_opt_d8", "pastis7": "eo_seg/s70j_b4375",
        "cloudsen12": "eo_seg/s70j3_c12_b4375", "kurosiwo": "eo_seg/umt_kurosiwo",
        "cell": "eo_terramesh/arm_a10crb3trnc_random"}
MAP_MB = {"pastis7": 10, "cloudsen12": 42, "kurosiwo": 16}       # examples a micro-batch (Thread 1, test B)
BEN_MB = {"S1": 78, "S2": 78, "S1S2": 40}                         # one condition a micro-batch (Thread 1, the mixture)
THRESH = 0.1
SEED = 20261206


def classes(ids: torch.Tensor, mask: torch.Tensor, map_name: str = "MAP") -> Counter:
    """Label-frame class counts of a (B, L) micro-batch from its modality ids: position t is keyed by token t + 1."""
    ids, mask = ids.long(), mask.long()
    if ids.dim() == 1:
        ids, mask = ids[None], mask[None]
    c = Counter()
    nxt, nmask = ids[:, 1:], mask[:, 1:]
    for v, n in zip(*torch.unique(torch.where(nmask == 0, torch.full_like(nxt, -1), nxt), return_counts=True)):
        v = int(v)
        name = "pad" if v == -1 else "delim" if v == 0 else (map_name if NAMES[v] == "MAP" else NAMES[v])
        c[name] += int(n)
    last_pad = int((mask[:, -1] == 0).sum())
    c["pad"] += last_pad                                           # the last position predicts nothing
    c["delim"] += ids.shape[0] - last_pad
    return c


def best(counts: Counter):
    """The best assignment of whole classes to 3 depths: (dev, 3*sum load^2, assignment, loads)."""
    names = sorted(counts)
    s = np.array([counts[n] for n in names], float)
    s /= s.sum()
    A = np.array(list(itertools.product(range(3), repeat=len(names))))          # (3^n, n)
    loads = np.stack([(A == d).astype(float) @ s for d in range(3)], 1)          # (3^n, 3)
    dev = np.abs(loads - 1 / 3).max(1)
    i = int(np.lexsort((3 * (loads ** 2).sum(1), dev))[0])
    return float(dev[i]), float(3 * (loads[i] ** 2).sum()), dict(zip(names, (A[i] + 1).tolist())), loads[i].round(4).tolist()


def pad_stack(items):
    L = max(int(x["attention_mask"].sum()) for x in items)
    ids = torch.stack([x["modality_ids"][:L] for x in items])
    mask = torch.stack([x["attention_mask"][:L] for x in items])
    return ids, mask


def main(n_replay: int = 240, n_task: int = 24, n_cell: int = 24) -> int:
    from util.env import load_dotenv
    load_dotenv()
    assert os.environ.get("TERRAMESH_TRAIN_TOK_ROOT"), "set TERRAMESH_TRAIN_TOK_ROOT"
    from hydra import initialize, compose
    from lm_dataset.load_dataset import load_dataset_from_config
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    kinds = defaultdict(list)                       # kind -> list of Counter, one a micro-batch
    t0 = time.time()
    with initialize(version_base=None, config_path="../../../conf/pretrain_vision"):
        ds = {k: load_dataset_from_config(compose(config_name=c)) for k, c in CFGS.items()}

    # replay: the temporal stage's own micro-batches (single-date 16 scenes, or one kit's locations)
    for i in rng.choice(len(ds["replay"]), n_replay, replace=False):
        mb = ds["replay"][int(i)]
        c = classes(mb["modality_ids"], mb["attention_mask"])
        B, L = mb["modality_ids"].shape          # single-date: 16 Major TOM scenes of at most 994 tokens (TemporalConfig)
        if not (B == 16 and L <= 994):
            kit ="+".join(m for m in ("S2L2A", "S1", "NDVI") if m in c) + ("" if "DEM" in c else "/noDEM")
            kinds[f"four-date {kit}"].append(c)
        else:
            kinds["single-date"].append(c)
    # maps: fixed-length examples, MAP_MB a micro-batch
    for k, per in MAP_MB.items():
        d = ds[k]
        for _ in range(n_task):
            items = [d[int(j)] for j in rng.choice(len(d), per, replace=False)]
            kinds[k].append(classes(*pad_stack(items), map_name=f"MAP_{k}"))
    # BEN: bucketed by condition, padded to the micro-batch's longest
    d, buckets = ds["ben"], defaultdict(list)
    for j in rng.permutation(len(d))[: 40 * max(BEN_MB.values())]:
        x = d[int(j)]
        m = set(x["modality_ids"].tolist())
        cond = "S1S2" if {1, 2} <= m else "S2" if 1 in m else "S1"
        buckets[cond].append(x)
    for cond, per in BEN_MB.items():
        xs = buckets[cond]
        for b in range(min(n_task, len(xs) // per)):
            kinds[f"ben {cond}"].append(classes(*pad_stack(xs[b * per:(b + 1) * per])))
    # the cell: 4 rows a micro-batch at max_length 1048, padding kept (as arm A trained)
    d = ds["cell"]
    for _ in range(n_cell):
        items = [d[int(j)] for j in rng.choice(len(d), 4, replace=False)]
        ids = torch.stack([x["modality_ids"] for x in items]); mask = torch.stack([x["attention_mask"] for x in items])
        kinds["CELL (control)"].append(classes(ids, mask))
    print(f"sampled in {time.time() - t0:.0f}s")

    res = {}
    for k, cs in sorted(kinds.items()):
        devs = [best(c)[0] for c in cs]
        mean = Counter()
        for c in cs:
            tot = sum(c.values())
            for n, v in c.items():
                mean[n] += v / tot / len(cs)
        mean_tokens = {n: sum(c[n] for c in cs) / len(cs) for n in mean}
        dv, bal, assign, loads = best(Counter({n: round(v * 1e6) for n, v in mean.items()}))
        res[k] = {"n_microbatches": len(cs), "dev_median": float(np.median(devs)), "dev_max": float(np.max(devs)),
                  "fails_rule": bool(np.median(devs) > THRESH),
                  "mean_tokens": mean_tokens,
                  "mean_shares": {n: round(v, 4) for n, v in sorted(mean.items(), key=lambda x: -x[1])},
                  "mean_best": {"dev": dv, "balancing_onehot": bal, "assignment": assign, "loads": loads}}

    # synthetic controls
    ctl = {"one_class": best(Counter({"X": 1}))[0], "three_equal": best(Counter({"A": 1, "B": 1, "C": 1}))[0]}
    ctl_ok = abs(ctl["one_class"] - 2 / 3) < 1e-9 and ctl["three_equal"] < 1e-9 and res["CELL (control)"]["dev_median"] < THRESH

    # (b) one table for every stream: best worst-stream dev over the mixture's kinds (mean compositions)
    mix = [k for k in res if k != "CELL (control)"]
    cls = sorted({n for k in mix for n in res[k]["mean_shares"]})
    S = np.array([[res[k]["mean_shares"].get(n, 0.0) for k in mix] for n in cls])        # (n_cls, n_kinds)
    S /= S.sum(0, keepdims=True)
    worst_best, assign_b, per_kind_b = 9.0, None, None
    for chunk in np.array_split(np.array(list(itertools.product(range(3), repeat=len(cls))), dtype=np.int8), 64):
        loads = np.stack([(chunk == d).astype(np.float32) @ S for d in range(3)], 2)    # (a, kinds, 3)
        w = np.abs(loads - 1 / 3).max(2)                                                  # (a, kinds)
        i = int(w.max(1).argmin())
        if w[i].max() < worst_best:
            worst_best, assign_b, per_kind_b = float(w[i].max()), (chunk[i] + 1).tolist(), w[i].round(4).tolist()
    shared = {"classes": cls, "worst_stream_dev": worst_best, "assignment": dict(zip(cls, assign_b)),
              "dev_per_kind": dict(zip(mix, per_kind_b))}

    # (c) share of an update's micro-batches whose kind fails, at the plan's mixture (3,300 updates)
    task_total = {"ben": 3915.21, "cloudsen12": 4734.58, "pastis7": 2726.43, "kurosiwo": 6391.68}   # test B
    per_update = {k: v / 3300 for k, v in task_total.items()}
    replay = 16 - sum(per_update.values())
    weight = {"single-date": replay / 2}
    four = [k for k in mix if k.startswith("four-date")]
    for k in four:
        weight[k] = replay / 2 * res[k]["n_microbatches"] / sum(res[q]["n_microbatches"] for q in four)
    bens = [k for k in mix if k.startswith("ben ")]
    for k in bens:      # conditions drawn uniformly per example; micro-batches in proportion to examples / per
        per = BEN_MB[k.split()[1]]
        weight[k] = per_update["ben"] * (1 / per) / sum(1 / BEN_MB[q.split()[1]] for q in bens)
    for k in MAP_MB:
        weight[k] = per_update[k]
    failing = sum(w for k, w in weight.items() if res[k]["fails_rule"]) / 16

    # (d) update-level load: every micro-batch of an update pooled, by its expected token counts
    pooled, fine = Counter(), {}
    for k, w in weight.items():
        for n, v in res[k]["mean_tokens"].items():
            pooled[n] += w * v
            fine[(k, n)] = w * v
    dv_u, bal_u, assign_u, loads_u = best(Counter({n: round(v) for n, v in pooled.items()}))
    tot = sum(fine.values()); load = [0.0, 0.0, 0.0]
    for key, v in sorted(fine.items(), key=lambda x: -x[1]):        # LPT: the largest class to the lightest depth
        load[int(np.argmin(load))] += v / tot
    update_level = {"pooled_shares": {n: round(v / sum(pooled.values()), 4) for n, v in pooled.most_common()},
                    "pooled_best": {"dev": dv_u, "balancing_onehot": bal_u, "assignment": assign_u, "loads": loads_u},
                    "fine_lpt": {"dev": float(np.abs(np.array(load) - 1 / 3).max()), "loads": [round(x, 4) for x in load],
                                 "n_classes": len(fine)}}

    verdict = any(res[k]["fails_rule"] for k in mix)
    out = {"rule": f"any stream's median best whole-class dev > {THRESH}", "verdict_forced_splits": verdict,
           "controls": {**ctl, "cell_median": res["CELL (control)"]["dev_median"], "ok": ctl_ok},
           "per_kind": res, "shared_table": shared, "update_weights": weight,
           "share_of_update_microbatches_failing": failing,
           "update_level": update_level, "seed": SEED}
    (OUT / "p1.json").write_text(json.dumps(out, indent=1))
    lines = [f"P1 (seed {SEED}): rule = {out['rule']}", f"controls: one class {ctl['one_class']:.4f} (2/3), "
             f"three equal {ctl['three_equal']:.4f} (0), cell median {res['CELL (control)']['dev_median']:.4f} (< 0.1): "
             f"{'OK' if ctl_ok else 'FAILED'}", ""]
    lines.append(f"{'kind':<28}{'n':>4}{'dev med':>9}{'dev max':>9}  fails  best assignment on the mean composition (depth) [loads]")
    for k, r in res.items():
        mb = r["mean_best"]
        lines.append(f"{k:<28}{r['n_microbatches']:>4}{r['dev_median']:>9.4f}{r['dev_max']:>9.4f}  {'YES ' if r['fails_rule'] else 'no  '}"
                     f"  {mb['assignment']} {mb['loads']}")
        lines.append(f"{'':<28}shares {r['mean_shares']}")
    lines += ["", f"(b) one table for every stream: best worst-stream dev {shared['worst_stream_dev']:.4f}, "
              f"{shared['assignment']}", f"    per kind {shared['dev_per_kind']}",
              f"(c) share of an update's micro-batches whose kind fails the rule: {failing:.3f}",
              f"(d) update-level load, classes pooled by modality: best dev {dv_u:.4f} {assign_u} {loads_u}",
              f"    pooled shares {update_level['pooled_shares']}",
              f"    every (kind, class) its own class, LPT: dev {update_level['fine_lpt']['dev']:.4f} "
              f"{update_level['fine_lpt']['loads']} over {len(fine)} classes",
              f"VERDICT: {'forced splits the cell did not have' if verdict else 'no forced split beyond the cell'}"]
    (OUT / "p1.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if ctl_ok else 1


if __name__ == "__main__":
    sys.exit(main())
