#!/usr/bin/env python
"""router-ctxbias (MoR router inputs, 2026-12-15): M-A4c's routed map-cell CE per row for the ctx-bias arms (C-mx, its
detached control CD-mx), on any card; and the read. `.venv` (workstation) or the mor-eo env (RCP pod). Notes and the
reading rule (written before any run): /data/enric/reports/paper_c/mor_router_inputs/notes/router-ctxbias.md.

    python router_ctx_units.py run --tag C42 --config eo_mor_mx/ctx_mx --run-dir DIR --ckpt 3300 --out DIR
    python router_ctx_units.py run --tag C42 ... --eval-tau 0.05     # diagnostic: training's soft forward at tau
    python router_ctx_units.py run --tag U2 --config eo_mor_mx/u2_mx ...   # the table model (depths fixed by its table)
    python router_ctx_units.py run --tag A42 --config eo_mor_mx/a_mx ... --sets pastis --check   # cross-card check
    python router_ctx_units.py read ...                                   # CPU

The run is router-attn's router_attn_units.py (31eb099) unchanged but for --eval-tau in place of --attn-scale. The
statistic is mor_ma4d_kv.py's (M-A4c's routed arm): for each row of PASTIS (482), CloudSen12 (4,815) and KuroSiwo
(1,000) in thread1_mix.build_eval's map sets, the mean CE of the 196 map-cell predictions, the model's own routing (a
learned router through DepthOverride's `assign` mode with an all-zero assignment, as M-A4c ran it), torch.manual_seed(42)
at each set's start. A ctx-bias model runs in eval mode: the hard key mask (eo/routing/ctx_bias.py; gate CB4: equal to
A's packing). fp32, TF32 off. --check: the unit equals M-A4c's stored TITAN X unit (ma4c/units/A42_<ckpt>.npz, arm 0)
to |mean diff| < 1e-4 per set; recorded, exit 1 if not.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mor_ma4d_kv as K  # noqa: E402  (blocks_of, PATTERN, NC, SETS, boot, verdict, logged)

MA4C = Path("/data/enric/reports/paper_c/mor_meeting/ma4c/units")
MA4D = Path("/data/enric/reports/paper_c/mor_meeting/ma4d/units")


def cmd_run(a):
    import torch
    import torch.nn.functional as F
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from eo.scripts.eval_forgetting import build_temporal
    from eo.eval import teacher_forced as TF
    from eo.data import thread1_mix as TM
    from eo.train import depth_table as DT
    from verify_mor_mx_eval import compose_cfg
    out = Path(a.out)
    tag = f"{a.tag}_{a.ckpt}" + (f"_tau{a.eval_tau:g}" if a.eval_tau is not None else "") + ("_check" if a.check else "")
    path = out / f"{tag}.npz"
    if path.with_suffix(".json").exists():
        print("skip", path)
        return 0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    torch.manual_seed(42)
    model, cfg, loaded = build_temporal(a.config, str(Path(a.run_dir) / f"checkpoint-{a.ckpt}"), device=dev)
    model.float()
    layer = TF.find_mor_layers(model)[0]
    table = getattr(layer, "eo_table", None)
    ov = TF.install_override(model, "assign") if hasattr(layer, "mor_router") else None
    if a.eval_tau is not None:      # diagnostic: the soft forward (training's) at this tau instead of the hard routing
        if getattr(layer, "eo_ctx", None) is None:
            raise SystemExit(f"{a.config}: --eval-tau needs a ctx_bias layer")
        layer.eo_ctx_eval_tau = float(a.eval_tau)
    meta_ctx = getattr(layer, "eo_ctx", None)
    if ov is None and table is None:
        raise SystemExit("a random router without a table: not this script's (M-A4c's units hold R42/R43)")
    st = {}
    layer.register_forward_hook(lambda _m, _i, o: st.__setitem__(
        "depth", (o.token_expert_indices.detach() + 1).cpu().numpy().astype(np.int8)))
    sets = TM.build_eval(compose_cfg(a.config, ["thread1.replay.record=null"] + list(a.override or [])))
    meta = {"tag": a.tag, "ckpt": a.ckpt, "run_dir": str(a.run_dir), "config": a.config, "loaded": str(loaded),
            "eval_tau": a.eval_tau, "ctx_bias": meta_ctx, "overrides": a.override, "table": table is not None, "repo": str(REPO), "torch": torch.__version__,
            "card": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "sets": {}}
    arrays = {}
    with torch.no_grad():
        for s in (a.sets.split(",") if a.sets else K.SETS):
            ts = time.time()
            ds = sets[s]
            torch.manual_seed(42)
            ce, dq, dsrc, mapids = [], [], [], []
            for i in range(len(ds)):
                mb = {k: ds[i][k] for k in ("input_ids", "attention_mask", "position_ids", "labels", "modality_ids")}
                if ov is not None:
                    ov.set_assignment(torch.zeros(mb["input_ids"].shape, dtype=torch.long))
                if table is not None:
                    layer.eo_table_slot = DT.slot_key_for(table, mb, mb["modality_ids"]).to(dev)
                    layer.eo_table_seed = DT.draw_seed(table["seed"], "eval", i, 0)
                h = model.model(**{k: mb[k].to(dev) for k in ("input_ids", "attention_mask", "position_ids")}).last_hidden_state
                d = st.pop("depth")
                rows = []
                for r in range(mb["input_ids"].shape[0]):
                    bl = K.blocks_of(mb["modality_ids"][r].numpy())
                    assert [k for k, _ in bl] == K.PATTERN[s], (s, [k for k, _ in bl])
                    mp = bl[-1][1]
                    valid = np.flatnonzero(mb["labels"][r, 1:].ne(-100).numpy())
                    assert np.array_equal(valid, np.arange(mp - 1, mp + K.NC)), (s, i, r)
                    rows.append((r, mp))
                    dq.append(d[r, mp - 1:mp - 1 + K.NC])
                    dsrc.append(np.stack([d[r, p:p + K.NC] for _, p in bl[:-1]]))
                    mapids.append(mb["input_ids"][r, mp:mp + K.NC].numpy().astype(np.int32))
                bi = torch.cat([torch.full((K.NC,), r) for r, _ in rows]).to(dev)
                qi = torch.cat([torch.arange(mp - 1, mp - 1 + K.NC) for _, mp in rows]).to(dev)
                tg = torch.cat([mb["labels"][r, mp:mp + K.NC] for r, mp in rows]).to(dev)
                hq = h[bi, qi]
                o = torch.cat([F.cross_entropy(model.lm_head(hq[k:k + 2048]).float(), tg[k:k + 2048], reduction="none")
                               for k in range(0, len(tg), 2048)])
                ce.append(o.view(len(rows), K.NC).cpu().numpy())
            if table is not None:
                layer.eo_table_slot = layer.eo_table_seed = None
            ce = np.concatenate(ce).astype(np.float32)
            arrays[f"{s}_ce"], arrays[f"{s}_dq"], arrays[f"{s}_dsrc"] = ce, np.stack(dq), np.stack(dsrc)
            arrays[f"{s}_mapids"] = np.stack(mapids)
            meta["sets"][s] = {"rows": int(len(ce)), "microbatches": len(ds), "seconds": round(time.time() - ts),
                               "mean_ce": float(ce.mean()),
                               "query_depth_share": [float((np.stack(dq) == k).mean()) for k in (1, 2, 3)],
                               "source_depth_share": [float((np.stack(dsrc) == k).mean()) for k in (1, 2, 3)]}
            print(tag, s, len(ce), "rows", meta["sets"][s]["seconds"], "s", f"{ce.mean():.6f}", flush=True)
    rc = 0
    if a.check:
        res = {}
        for s in meta["sets"]:
            with np.load(MA4C / f"A42_{a.ckpt}.npz") as z:
                ref = z[f"{s}_ce"][0]
            same = ref.shape == arrays[f"{s}_ce"].shape
            res[s] = {"mean_diff": float(arrays[f"{s}_ce"].mean() - ref.mean()) if same else None,
                      "max_abs_row": float(np.abs(arrays[f"{s}_ce"] - ref).max()) if same else None}
        ok = all(v["mean_diff"] is not None and abs(v["mean_diff"]) < 1e-4 for v in res.values())
        meta["cross_card_check"], meta["cross_card_pass"] = res, ok
        print("CROSS-CARD", "PASS" if ok else "FAIL", json.dumps(res), flush=True)
        rc = 0 if ok else 1
    meta["seconds"], meta["time"] = round(time.time() - t0), time.strftime("%Y-%m-%d %H:%M:%S")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print("wrote", path, f"{meta['seconds']} s", flush=True)
    return rc



def cmd_read(a):
    from router_ctx_read import read
    return read(a)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--config", required=True)
    r.add_argument("--run-dir", required=True)
    r.add_argument("--ckpt", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--sets", default=None)
    r.add_argument("--eval-tau", type=float, default=None)
    r.add_argument("--check", action="store_true")
    r.add_argument("--override", action="append", help="a hydra override for the eval sets' config (a site's data roots)")
    d = sub.add_parser("read")
    d.add_argument("--units", nargs="+", required=True, help="dirs holding this read's units (searched in order)")
    d.add_argument("--runs", required=True, help='JSON {"C42": pulled run dir, ...}')
    d.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.exit(cmd_run(a) if a.cmd == "run" else cmd_read(a))


if __name__ == "__main__":
    main()
