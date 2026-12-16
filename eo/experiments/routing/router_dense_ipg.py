#!/usr/bin/env python
"""router-dense (16 Dec 2026), notes §3.6: the input-path gradient. Per parameter group outside the router that the
marginal reaches, ||grad of the marginal|| against ||grad of the LM loss|| (the trainer adds the marginal with coeff 1.0),
on D42's checkpoint-3300 and at init (seed 3, as the gate's RD4), on verify_router_dense's batches (pastis and the single
stream, 4 rows each), explore rate 0.2, three masks each. CPU, fp32.
    python router_dense_ipg.py > input_path_grad_d42.json
"""
import json
import sys
from pathlib import Path

import torch
W = str(Path(__file__).resolve().parents[3])
sys.path[:0] = [W, W + "/eo/scripts"]
import verify_router_dense as G
from eo.routing import dense_exits as DE
CK = Path("/data/enric/runs/pretrain/mor_router_inputs/router-dense/mxdense_rd_s42_20261215_2215/checkpoint-3300")
torch.manual_seed(0)
out = {}
for tag in ("init", "ckpt3300"):
    m, cfg = G.build(G.ARM, seed=3)
    if tag == "ckpt3300":
        sd = G.ckpt_sd(CK)
        miss, unexp = m.load_state_dict(sd, strict=False)
        out["load"] = {"missing": list(miss)[:5], "unexpected": list(unexp)[:5], "n_missing": len(miss)}
    lay = G.mor_layer(m)
    rp = {n for n, _ in G.router_params(m)}
    acc = {}
    for s, mb in G.batches(rows=4):
        for seed in (1, 2, 3):
            m.train()
            lay.eo_dense_explore = DE.explore_mask(mb["labels"], 0.2, seed)
            o = m(**G.inputs(mb), labels=mb["labels"])
            lay.eo_dense_explore = None
            ctx, lay.eo_dense_out = lay.eo_dense_out, None
            res = DE.score(m, ctx, mb["labels"])
            g_lm, g_mg = G.grads(m, o.loss), G.grads(m, res["loss"])
            for k in g_mg:
                if k in rp or g_mg[k] is None or float(g_mg[k].abs().max()) == 0:
                    continue
                grp = ".".join(k.split(".")[:3] if k.startswith("model.layers") else k.split(".")[:2])
                a = acc.setdefault(f"{s}", {}).setdefault(grp, [0.0, 0.0])
                a[0] += float(g_mg[k].float().pow(2).sum()); a[1] += float(g_lm[k].float().pow(2).sum()) if g_lm[k] is not None else 0.0
    out[tag] = {s: {g: {"marginal": v[0] ** .5, "lm": v[1] ** .5, "ratio": (v[0] / v[1]) ** .5 if v[1] else None}
                    for g, v in d.items()} for s, d in acc.items()}
print(json.dumps(out, indent=1))
