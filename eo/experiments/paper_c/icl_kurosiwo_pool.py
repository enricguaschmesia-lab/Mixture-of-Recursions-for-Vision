#!/usr/bin/env python
"""Paper C, flagship 1, test I2: which KuroSiwo training samples can serve as in-context examples?
(docs/plans/paper_c_icl.md, "Tests before the plan", I2; its rule was written before any number here. `a2seg`, CPU.)

Reads the masks of GEO-Bench-2's KuroSiwo train (4,000) and val (1,000) samples from the tortilla, remapped as A2 reads
them (sources.KUROSIWO_CLASS_MAPPING: No Data 0, No Water 1, Permanent Water 2, Flood 3), and describes each sample's
class shares: counts and flood events of samples with Flood >= 1/2/5/10%, Permanent Water >= 0.5/1%, both, and No Water
>= 99%. The rule fixes the example pool: Flood >= x and Permanent Water >= y, stepping x through 10, 5, 2, 1% and within
each x, y through 1, 0.5, 0%; the first pair leaving >= 200 train samples from >= 10 events. The test split is never
opened (sources refuses it).

Gates, each with a control: GI4, the masks read here equal sources.kurosiwo_sample's for 16 samples (control: the
unmapped masks differ at every pixel); GI5, the train pixel totals equal G2's stored prior (control: the unmapped totals
differ).

    conda activate a2seg && python eo/experiments/paper_c/icl_kurosiwo_pool.py [--out /data/enric/reports/paper_c/icl/i2]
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

from eo.geobench import sources as GS  # noqa: E402

OUT = Path("/data/enric/reports/paper_c/icl/i2")
PRIOR = Path("/data/enric/reports/a2_seg/umt/g2/class_prior_kurosiwo.json")
CLASSES = ("No Data", "No Water", "Permanent Water", "Flood")
FLOOD_X = (0.10, 0.05, 0.02, 0.01)
PW_Y = (0.01, 0.005, 0.0)
MIN_SAMPLES, MIN_EVENTS = 200, 10
N_GATE = 16


def read_mask(idx: int):
    """(mapped (224, 224) uint8, raw (224, 224) int64) of a train or val sample: the mask part alone."""
    import rasterio
    t = GS._kurosiwo_table()
    if t.split.iloc[int(idx)] not in ("train", "val"):
        raise PermissionError(f"KuroSiwo row {idx} is {t.split.iloc[int(idx)]}: the test split is never opened")
    row = GS._kurosiwo_taco().read(int(idx))
    with rasterio.open(row.read(GS.KUROSIWO_PARTS["mask"])) as s:
        raw = s.read()[0].astype(np.int64)
    if not np.isin(raw, list(GS.KUROSIWO_CLASS_MAPPING)).all():
        raise ValueError(f"row {idx}: mask values {np.unique(raw)}")
    lab = np.zeros_like(raw)
    for o, n in GS.KUROSIWO_CLASS_MAPPING.items():
        lab[raw == o] = n
    return lab.astype(np.uint8), raw


def describe(shares: np.ndarray, events: np.ndarray) -> dict:
    flood, pw, nw = shares[:, 3], shares[:, 2], shares[:, 1]
    out = {"n": int(len(shares)), "events": int(len(np.unique(events)))}

    def cnt(m):
        return {"samples": int(m.sum()), "events": int(len(np.unique(events[m])))}
    for x in FLOOD_X:
        out[f"flood>={x:g}"] = cnt(flood >= x)
    for y in (0.005, 0.01):
        out[f"pw>={y:g}"] = cnt(pw >= y)
    for x in FLOOD_X:
        for y in (0.005, 0.01):
            out[f"flood>={x:g}&pw>={y:g}"] = cnt((flood >= x) & (pw >= y))
    out["no_water>=0.99"] = cnt(nw >= 0.99)
    out["any_flood"] = cnt(flood > 0)
    out["mean_share"] = dict(zip(CLASSES, shares.mean(0).round(5).tolist()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    t0 = time.time()
    table = GS.kurosiwo_table()
    res = {"what": "Paper C ICL plan, test I2 (docs/plans/paper_c_icl.md)", "written": None,
           "tortilla": str(GS.KUROSIWO_FILE), "rule": {"flood_x": FLOOD_X, "pw_y": PW_Y, "min_samples": MIN_SAMPLES,
                                                         "min_events": MIN_EVENTS}}
    data = {}
    for split in ("train", "val"):
        sub = table[table.split == split].reset_index(drop=True)
        shares = np.zeros((len(sub), 4))
        px = np.zeros(4, dtype=np.int64)
        px_raw = np.zeros(4, dtype=np.int64)
        for i, idx in enumerate(sub.idx.values):
            lab, raw = read_mask(int(idx))
            c = np.bincount(lab.ravel(), minlength=4)
            shares[i] = c / lab.size
            px += c
            px_raw += np.bincount(raw.ravel(), minlength=4)
        data[split] = (sub, shares, px, px_raw)
        print(f"{split}: {len(sub)} masks read ({time.time() - t0:.0f} s)", flush=True)

    # GI4: the reader against sources.kurosiwo_sample
    sub = data["train"][0]
    eq = fired = 0
    for idx in sub.idx.values[:N_GATE]:
        lab, raw = read_mask(int(idx))
        ref = GS.kurosiwo_sample(int(idx))["mask"]
        eq += bool(np.array_equal(lab, ref))
        fired += bool((raw != ref).all())
    gi4 = {"check": "GI4 the masks equal sources.kurosiwo_sample's", "status": "PASS" if eq == fired == N_GATE else "FAIL",
           "detail": f"{eq}/{N_GATE} equal; control (unmapped) differs at every pixel in {fired}/{N_GATE}"}
    # GI5: the train totals against G2's stored prior
    prior = json.loads(PRIOR.read_text())["pixels"]
    want = np.array([prior[c] for c in CLASSES], dtype=np.int64)
    px, px_raw = data["train"][2], data["train"][3]
    gi5 = {"check": "GI5 the train pixel totals equal G2's stored prior", "status":
           "PASS" if np.array_equal(px, want) and not np.array_equal(px_raw, want) else "FAIL",
           "totals": px.tolist(), "prior": want.tolist(), "control_unmapped": px_raw.tolist(),
           "control_fired": not np.array_equal(px_raw, want)}
    res["gates"] = [gi4, gi5]
    print(json.dumps(res["gates"]), flush=True)

    # the description and the rule
    for split in ("train", "val"):
        sub, shares, _, _ = data[split]
        res[split] = describe(shares, sub.actid.values)
    sub, shares, _, _ = data["train"]
    flood, pw, ev = shares[:, 3], shares[:, 2], sub.actid.values
    pick = None
    tried = []
    for x in FLOOD_X:
        for y in PW_Y:
            m = (flood >= x) & (pw >= y)
            n_s, n_e = int(m.sum()), int(len(np.unique(ev[m])))
            tried.append({"flood": x, "pw": y, "samples": n_s, "events": n_e})
            if pick is None and n_s >= MIN_SAMPLES and n_e >= MIN_EVENTS:
                pick = {"flood": x, "pw": y, "samples": n_s, "events": n_e}
        if pick is not None:
            break
    res["rule_steps"] = tried
    res["pool_rule"] = pick
    if pick is not None:
        m = (flood >= pick["flood"]) & (pw >= pick["pw"])
        pool = sub[m]
        res["pool"] = {"idx": pool.idx.astype(int).tolist(), "id": pool["id"].astype(str).tolist(),
                       "actid": pool.actid.astype(str).tolist(),
                       "per_event": {str(k): int(v) for k, v in pool.actid.value_counts().items()},
                       "mean_share": dict(zip(CLASSES, shares[m].mean(0).round(5).tolist()))}
    res["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    res["seconds"] = time.time() - t0
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "i2.json").write_text(json.dumps(res, indent=1, default=str))
    np.savez(a.out / "shares.npz", train_idx=data["train"][0].idx.values, train=data["train"][1],
             val_idx=data["val"][0].idx.values, val=data["val"][1])
    print(json.dumps({k: res[k] for k in ("train", "val", "pool_rule", "rule_steps")}, indent=1, default=str), flush=True)
    print(f"-> {a.out / 'i2.json'} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
