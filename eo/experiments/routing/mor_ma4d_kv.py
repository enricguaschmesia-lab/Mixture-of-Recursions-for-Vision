#!/usr/bin/env python
"""M-A4d (docs/plans/paper_c_mor_analyses.md, M-A4's reading 3): the map tasks' routed CE for the KV-sharing arms and
their references. `.venv`; one unit = one (model, save) on the GTX Titan X at fp32, under the shared lock; run from the
read's frozen tree (PROBE_TREE), which carries eo/generate/conditional.build_model's sharing fix.

    python mor_ma4d_kv.py run --model K42 --ckpt 3300 [--run-dir DIR]
    python mor_ma4d_kv.py run --model A42 --ckpt 3300 --sets pastis --check      # gate K8

The statistic is M-A4c's routed arm, unchanged: for each row of PASTIS (482), CloudSen12 (4,815) and KuroSiwo (1,000)
in thread1_mix.build_eval's map sets, the mean CE of the 196 map-cell predictions (query = BO_MAP for cell 0, else map
cell c - 1), the model's own routing, the random router drawn under torch.manual_seed(42) from each set's start (as
M-A4b and M-A4c). Each unit also keeps the depths taken at the 196 queries and at each source block's 196 cells, for
the plan's descriptive reads. K8: A42 at checkpoint-3300 on PASTIS through this tree must equal M-A4c's stored routed
arm (ma4c/units/A42_3300.npz, arm 0) exactly; control: M-A4c's 1980 unit differs.

The rule is the plan's (M-A4d, "Rule (written before any number)"); the read that applies it is written before any
K-mx number exists.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

TREE = os.environ.get("PROBE_TREE", "/data/enric/reports/paper_c/mor_meeting/ma4d/tree")
OUT = Path("/data/enric/reports/paper_c/mor_meeting/ma4d")
MA4C = Path("/data/enric/reports/paper_c/mor_meeting/ma4c/units")
W, PH3 = Path("/data/enric/runs/mor_ma1_weights"), Path("/data/enric/runs/pretrain/phase3")
MODELS = {"A42": (W / "mxa_m1_s42_20261208_0325", "eo_mor_mx/a_mx"),
          "A43": (W / "mxa_m2_s43_20261208_1608", "eo_mor_mx/a_mx_s43"),
          "R42": (PH3 / "mxr_m1_s42_20261208_1133", "eo_mor_mx/r_mx"),
          "R43": (PH3 / "mxr_m2_s43_20261208_2049", "eo_mor_mx/r_mx_s43"),
          "K42": (None, "eo_mor_mx/k_mx"), "K43": (None, "eo_mor_mx/k_mx_s43"), "KR42": (None, "eo_mor_mx/kr_mx")}
SETS = ("pastis", "cloudsen12", "kurosiwo")
PATTERN = {"pastis": [1] * 7 + [10], "cloudsen12": [1, 10], "kurosiwo": [4, 2, 2, 2, 10]}
NC = 196


def blocks_of(mods):
    """mods [L] -> list of (modality, start) for runs of one nonzero id of length >= 2, each 196 long (M-A4c's)."""
    out, p, L = [], 0, len(mods)
    while p < L:
        q = p
        while q < L and mods[q] == mods[p]:
            q += 1
        if mods[p] != 0 and q - p >= 2:
            assert q - p == NC, (int(mods[p]), q - p)
            out.append((int(mods[p]), p))
        p = q
    return out


def cmd_run(a):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, TREE)
    sys.path.insert(0, TREE + "/eo/scripts")
    os.chdir(TREE)
    tag = f"{a.model}_{a.ckpt}" + ("_check" if a.check else "")
    path = OUT / "units" / f"{tag}.npz"
    if path.with_suffix(".json").exists():
        return print("skip", path)
    assert torch.cuda.device_count() == 1 and "GTX TITAN X" in torch.cuda.get_device_name(0)
    t0 = time.time()
    from eo.scripts.eval_forgetting import build_temporal
    from eo.eval import teacher_forced as TF
    from eo.data import thread1_mix as TM
    from verify_mor_mx_eval import compose_cfg
    run_dir, conf = MODELS[a.model]
    run_dir = Path(a.run_dir) if a.run_dir else run_dir
    if run_dir is None:
        raise SystemExit(f"{a.model}: give --run-dir")
    torch.manual_seed(42)
    model, cfg, loaded = build_temporal(conf, str(run_dir / f"checkpoint-{a.ckpt}"), device="cuda")
    layer = TF.find_mor_layers(model)[0]
    assert layer.eo_table is None
    sharing = bool(cfg.get("kv_sharing") and cfg.kv_sharing.get("enable"))
    assert sharing == a.model.startswith("K"), (a.model, sharing)
    kv = getattr(model.model.config, "kv_sharing", None)       # set only by set_kv_sharing_config
    assert bool(kv is not None and kv.get("enable")) == sharing, (a.model, kv)
    # learned routers through DepthOverride's assign mode with an all-zero assignment (the router's own choice), as
    # M-A4c's routed arm ran them, so the statistic is that arm's bit for bit (K8)
    ov = TF.install_override(model, "assign") if hasattr(layer, "mor_router") else None
    st = {}

    def hook(_m, _i, o):
        st["depth"] = (o.token_expert_indices.detach() + 1).cpu().numpy().astype(np.int8)
    layer.register_forward_hook(hook)
    sets = TM.build_eval(compose_cfg(conf, ["thread1.replay.record=null"]))
    meta = {"model": a.model, "ckpt": a.ckpt, "run_dir": str(run_dir), "config": conf, "loaded": str(loaded),
            "kv_sharing": sharing, "tree": TREE, "torch": torch.__version__, "card": torch.cuda.get_device_name(0),
            "sets": {}}
    arrays = {}
    with torch.no_grad():
        for s in (a.sets.split(",") if a.sets else SETS):
            ts = time.time()
            ds = sets[s]
            torch.manual_seed(42)
            ce, dq, dsrc, mapids = [], [], [], []
            for i in range(len(ds)):
                mb = {k: ds[i][k] for k in ("input_ids", "attention_mask", "position_ids", "labels", "modality_ids")}
                if ov is not None:
                    ov.set_assignment(torch.zeros(mb["input_ids"].shape, dtype=torch.long))
                h = model.model(**{k: mb[k].cuda() for k in ("input_ids", "attention_mask", "position_ids")}).last_hidden_state
                d = st.pop("depth")
                rows = []
                for r in range(mb["input_ids"].shape[0]):
                    bl = blocks_of(mb["modality_ids"][r].numpy())
                    assert [k for k, _ in bl] == PATTERN[s], (s, [k for k, _ in bl])
                    mp = bl[-1][1]
                    valid = np.flatnonzero(mb["labels"][r, 1:].ne(-100).numpy())
                    assert np.array_equal(valid, np.arange(mp - 1, mp + NC)), (s, i, r)
                    rows.append((r, mp, [p for _, p in bl[:-1]]))
                    dq.append(d[r, mp - 1:mp - 1 + NC])
                    dsrc.append(np.stack([d[r, p:p + NC] for _, p in bl[:-1]]))
                    mapids.append(mb["input_ids"][r, mp:mp + NC].numpy().astype(np.int32))
                bi = torch.cat([torch.full((NC,), r) for r, _, _ in rows]).cuda()
                qi = torch.cat([torch.arange(mp - 1, mp - 1 + NC) for _, mp, _ in rows]).cuda()
                tg = torch.cat([mb["labels"][r, mp:mp + NC] for r, mp, _ in rows]).cuda()
                hq = h[bi, qi]
                out = torch.cat([F.cross_entropy(model.lm_head(hq[k:k + 2048]).float(), tg[k:k + 2048], reduction="none")
                                 for k in range(0, len(tg), 2048)])
                ce.append(out.view(len(rows), NC).cpu().numpy())
            ce = np.concatenate(ce).astype(np.float32)
            arrays[f"{s}_ce"], arrays[f"{s}_dq"], arrays[f"{s}_dsrc"] = ce, np.stack(dq), np.stack(dsrc)
            arrays[f"{s}_mapids"] = np.stack(mapids)
            logged = None
            try:
                hist = json.loads((run_dir / f"checkpoint-{a.ckpt}" / "trainer_state.json").read_text())["log_history"]
                logged = [e[f"eval_{s}_loss"] for e in hist if e.get("step") == a.ckpt and f"eval_{s}_loss" in e][-1]
            except (IndexError, KeyError, OSError):
                pass
            meta["sets"][s] = {"rows": int(len(ce)), "microbatches": len(ds), "seconds": round(time.time() - ts),
                               "mean_ce": float(ce.mean()), "logged_eval_loss": logged,
                               "query_depth_share": [float((np.stack(dq) == k).mean()) for k in (1, 2, 3)],
                               "source_depth_share": [float((np.stack(dsrc) == k).mean()) for k in (1, 2, 3)]}
            print(a.model, a.ckpt, s, len(ce), "rows", meta["sets"][s]["seconds"], "s", f"{ce.mean():.6f}", flush=True)
    rc = 0
    if a.check:                                   # K8
        res = {}
        for s in meta["sets"]:
            with np.load(MA4C / f"A42_{a.ckpt}.npz") as z:
                ref = z[f"{s}_ce"][0]
            with np.load(MA4C / f"A42_{1980 if a.ckpt == 3300 else 3300}.npz") as z:
                other = z[f"{s}_ce"][0]
            res[s] = {"equal_to_ma4c": bool(ref.shape == arrays[f"{s}_ce"].shape and np.array_equal(ref, arrays[f"{s}_ce"])),
                      "max_abs": float(np.abs(ref - arrays[f"{s}_ce"]).max()) if ref.shape == arrays[f"{s}_ce"].shape else None,
                      "control_other_save_differs": bool(not np.array_equal(other, arrays[f"{s}_ce"]))}
        meta["K8"] = res
        ok = a.model == "A42" and all(v["equal_to_ma4c"] and v["control_other_save_differs"] for v in res.values())
        meta["K8_pass"] = ok
        print("K8", "PASS" if ok else "FAIL", json.dumps(res), flush=True)
        rc = 0 if ok else 1
    meta["seconds"], meta["time"] = round(time.time() - t0), time.strftime("%Y-%m-%d %H:%M:%S")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print("wrote", path, f"{meta['seconds']} s", flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", choices=list(MODELS), required=True)
    r.add_argument("--ckpt", type=int, choices=(1980, 3300), required=True)
    r.add_argument("--run-dir", default=None)
    r.add_argument("--sets", default=None)
    r.add_argument("--check", action="store_true", help="gate K8 (A42 only)")
    a = ap.parse_args()
    return cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
