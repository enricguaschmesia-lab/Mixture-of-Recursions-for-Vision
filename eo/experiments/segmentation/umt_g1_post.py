#!/usr/bin/env python
"""A2 universal map tokenizer, G1 (docs/plans/a2_universal_map_tokenizer.md, "G1", pre-registered 2026-11-29): the held-out
tokenizer's steps between its training and its cell. `a2seg`.

    python -m eo.experiments.segmentation.umt_g1_post freeze               # no GPU
    python -m eo.experiments.segmentation.umt_g1_post ceilings --expect-gpu "GTX TITAN X"
    python -m eo.experiments.segmentation.umt_g1_post q1

freeze    b224_4375_lo12 exactly as Step 1 froze its shortlist and 7.0j froze b224_4375_long: step1_O_shortlist's own
          collect(), attach_rescores() and freeze(), under band `heldout`, whether or not it passes rule 1.3's bar
          (frozen/heldout_B_b224_4375_lo12; freeze() refuses an existing directory). Checked first: 196 tokens, 4,375
          codes, 14 x 14, FSQ 7-5-5-5-5, the nearest rule, and held_out.json naming CloudSen12.
ceilings  its frozen val ceilings (Step 1's read: PASTIS fold 4, CloudSen12, LULC), its KuroSiwo val ceiling (the val maps
          encoded with it, then eo.eval.seg.score, as U3 read b4375_224), and its CloudSen12 val ceiling through the
          scorer from the stored MAP_b4375l12_224 tokens (validity: = the frozen record's within 1e-4)
          -> /data/enric/reports/a2_seg/umt/g1/ceilings.json
q1        Q1 = log10(training tokens / codes used) on CloudSen12's 288,000 training views of MAP_b4375l12_224
          -> /data/enric/reports/a2_seg/umt/g1/q1_cloudsen12.json
"""
from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import numpy as np

OUT = Path("/data/enric/reports/a2_seg/umt/g1")
NAME, BAND, ARM = "B:b224_4375_lo12", "heldout", "b4375l12_224"
WANT = {"tokens": 196, "n_codes": 4_375, "grid": [14, 14], "input_size": 224, "fsq_levels": [7, 5, 5, 5, 5]}
C12 = Path("/data/enric/data/geobench2/cloudsen12/tok")


def cmd_freeze() -> None:
    from eo.experiments.segmentation import step1_O_shortlist as O
    ho = O.ROOT / "B" / "rcp" / "b224_4375_lo12" / "held_out.json"
    h = json.loads(ho.read_text())
    if h.get("held_out") != ["cloudsen12"] or h.get("monitor_mean_over") != ["pastis", "lulc"]:
        raise SystemExit(f"{ho}: {h}")
    rows = O.collect()
    O.attach_rescores(rows)
    r = {x["name"]: x for x in rows}.get(NAME)
    if r is None:
        raise SystemExit(f"{NAME}: not among Step 1's read candidates")
    tok = r["tokenizer"]
    got = {"tokens": r["tokens"], "n_codes": r["n_codes"], "grid": list(tok.get("grid") or []),
           "input_size": tok.get("input_size"), "fsq_levels": list(tok.get("fsq_levels") or [])}
    if got != WANT or r["rule"] != {"rule": "nearest"}:
        raise SystemExit(f"{NAME}: {got}, rule {r['rule']}: not the pre-registered {WANT} with the nearest rule")
    rec = O.freeze(r, BAND)
    d = O.ROOT / "frozen" / f"{BAND}_{NAME.replace(':', '_')}"
    rec["passes"] = bool(r["passes"])
    rec["held_out"] = h
    rec["bar_exception"] = {
        "rule": "A2 universal map tokenizer plan, G1 (pre-registered 2026-11-29): the held-out test's tokenizer, "
                "b224_4375_long's recipe without CloudSen12's maps, frozen whether or not it passes rule 1.3's bar, "
                "under band 'heldout'; never A2's pick",
        "bar": O.BAR, "ceilings": rec["ceilings"],
        "passes_per_set": {k: bool(rec["ceilings"][k] >= O.BAR[k]) for k in O.DATASETS}, "passes": bool(r["passes"])}
    p = d / "record.json"
    p.chmod(p.stat().st_mode | stat.S_IWUSR)
    p.write_text(json.dumps(rec, indent=1))
    p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    print(json.dumps({"frozen": NAME, "dir": str(d), "ceilings": rec["ceilings"], "passes": rec["passes"],
                      "files": len(rec["frozen_files_sha256"])}, indent=1), flush=True)


def cmd_ceilings(expect_gpu: str | None) -> None:
    import pandas as pd
    import torch
    from eo.eval import seg as SEG
    from eo.maps import frozen
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from tokenize_maps import encode_maps
    gpu = torch.cuda.get_device_name(0)
    if expect_gpu and expect_gpu not in gpu:
        raise SystemExit(f"expected {expect_gpu}, CUDA returned {gpu}")
    rec = frozen.record(ARM)
    tok = frozen.load(ARM, "cuda")
    from eo.maps import sets
    lab, ids = sets.load("kurosiwo", "val")
    kv = pd.read_parquet("/data/enric/data/geobench2/kurosiwo/tok/views.parquet")
    kv = kv[kv.split == "val"].reset_index(drop=True)
    assert kv.sample_id.tolist() == [int(i) for i in ids]
    codes = np.concatenate([encode_maps(tok, "kurosiwo", np.asarray(lab[s:s + 256])) for s in range(0, len(lab), 256)])
    ks = SEG.score("kurosiwo", ARM, codes, kv, tok=tok)
    v = pd.read_parquet(C12 / "views.parquet")
    va = v[v.split == "val"].reset_index(drop=True)
    stored = np.load(C12 / f"MAP_{ARM}" / "tokens.npy", mmap_mode="r")
    cs = SEG.score("cloudsen12", ARM, np.asarray(stored[va.view.values]), va, tok=tok)
    out = {"frozen": rec["ceilings"], "kurosiwo": float(ks["result"]["mIoU"]),
           "kurosiwo_per_class": [float(x) for x in ks["result"]["iou_per_class"]],
           "cloudsen12_scorer": float(cs["result"]["mIoU"]),
           "cloudsen12_per_class": [float(x) for x in cs["result"]["iou_per_class"]], "gpu": gpu}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ceilings.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


def cmd_q1() -> None:
    import pandas as pd
    v = pd.read_parquet(C12 / "views.parquet")
    t = np.load(C12 / f"MAP_{ARM}" / "tokens.npy", mmap_mode="r")
    x = np.asarray(t[v.view.values[v.split == "train"]]).ravel()
    u = int(len(np.unique(x)))
    out = {"tokens": int(x.size), "used": u, "Q1": float(np.log10(x.size / u))}
    (OUT / "q1_cloudsen12.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    eg = sys.argv[sys.argv.index("--expect-gpu") + 1] if "--expect-gpu" in sys.argv else None
    {"freeze": cmd_freeze, "ceilings": lambda: cmd_ceilings(eg), "q1": cmd_q1}[cmd]()
