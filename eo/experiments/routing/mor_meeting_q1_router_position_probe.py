"""Meeting of 9 Dec 2026, takeaway 6: does the MoR router's INPUT carry the token's position in the image? (Q1)

Written 2026-12-09 19:10 CET, before any of its numbers.

From the code (not measured here): the model has no absolute position embedding; RoPE rotates queries and keys inside
attention and never enters the residual stream. The router (`mor_router`, an MLP) reads the hidden state entering the
shared block, i.e. after the first unique layer, once per token. So the router never sees a positional encoding
directly; it can know a token's position only if layer 0's attention (RoPE + the causal mask) writes it into the state.
This probe measures whether it does, and whether the router's own output varies with it.

Model: the mixture cell's learned-router runs A42 (`mxa_m1_s42_20261208_0325`) and A43 (`mxa_m2_s43_20261208_1608`)
at checkpoint-3300, and A42 at checkpoint-990 (early), built as Read-1's E1 built them (`eo_mor_mx/a_mx[_s43]`), on
the first 256 held-out val_clean nc rows of `eo_terramesh/arm_b10ctrxnc_vanilla` (Read-1's E1 rows, in loader order),
fp32, GTX Titan X. Positions: image tokens only (input frame), 980 a row.

Targets: patch row (0-13), patch column (0-13), index in the block (0-195), the block's order in the row (0-4), and
the RoPE position id.

Probe: ridge on standardised features. Rows 0-127 fit, 128-191 choose lambda from n_fit x {1e-4 .. 10} (an endpoint
choice is flagged "edge"), 192-255 test. Regression R^2 and, for row and column, the argmax accuracy of a one-vs-rest
ridge over 14 classes (chance about 0.071).

Features, and the controls:
  router_in   the router's input (the read);
  embed       the token embeddings, layer 0's input (control: token identity alone);
  untrained   the router's input in the same architecture at random init (control: what RoPE and the mask give
              without training);
  shuffled    router_in with the targets permuted across the fit rows (control: the probe's own overfit);
  router_out  the router's 3 logits (the output side: does the routing decision vary with position?).

Reading rule, fixed now. For row and for column, on BOTH A42 and A43 at 3300:
  "encoded"      test R^2 >= 0.10 AND >= max(embed, untrained, shuffled) + 0.10, or accuracy >= 0.143 AND
                 >= max(controls) + 0.05;
  "not encoded"  R^2 <= shuffled + 0.02 AND accuracy <= max(controls) + 0.02;
  otherwise      "weak".
The same rule reads router_out ("the router's decision varies with position"), against its own shuffled control only
(the 576-wide controls do not apply to 3 logits). The other targets are descriptive.
Outputs: /data/enric/reports/paper_c/mor_meeting/q1/probe.json; log /data/enric/logs/paper_c/mor_meeting_q1.log.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

TREE = os.environ.get("PROBE_TREE", "/data/enric/rcp_mormx/p2/tree_mxg")
sys.path.insert(0, TREE)
os.chdir(TREE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from eo.eval import teacher_forced as TF  # noqa: E402
from eo.generate import conditional as G  # noqa: E402
from eo.scripts.eval_forgetting import build_temporal  # noqa: E402

PH3 = Path("/data/enric/runs/pretrain/phase3")
OUT = Path("/data/enric/reports/paper_c/mor_meeting/q1")
N_ROWS, BATCH = 256, 4
FIT, SEL = slice(0, 128), slice(128, 192)
TEST = slice(192, 256)
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
MODELS = [  # (tag, model config, run dir, checkpoint or None for random init)
    ("A42_3300", "eo_mor_mx/a_mx", "mxa_m1_s42_20261208_0325", "checkpoint-3300"),
    ("A43_3300", "eo_mor_mx/a_mx_s43", "mxa_m2_s43_20261208_1608", "checkpoint-3300"),
    ("A42_990", "eo_mor_mx/a_mx", "mxa_m1_s42_20261208_0325", "checkpoint-990"),
    ("untrained", "eo_mor_mx/a_mx", None, None),
]


def capture(model, loader):
    """Per row: router input [L, H], embeddings [L, H], router logits [L, 3], modality ids [L], position ids [L]."""
    mor = TF.find_mor_layers(model)[0]
    got = {}

    def h_router(_m, inputs, out):
        got["router_in"] = inputs[0].detach().float().cpu()
        got["router_out"] = out.detach().float().cpu()

    def h_embed(_m, inputs, out):
        got["embed"] = out.detach().float().cpu()

    hs = [mor.mor_router.register_forward_hook(h_router),
          model.get_input_embeddings().register_forward_hook(h_embed)]
    rows = []
    try:
        with torch.no_grad():
            for batch in loader:
                batch = dict(batch)
                mids = batch.pop("modality_ids")
                batch.pop("labels")
                inputs = {k: v.to("cuda") for k, v in batch.items()}
                got.clear()
                model(**inputs)
                for b in range(mids.shape[0]):
                    rows.append({k: got[k][b].numpy().astype(np.float16) for k in ("router_in", "router_out", "embed")}
                                | {"mids": mids[b].numpy(), "pos": batch["position_ids"][b].numpy(),
                                   "att": batch["attention_mask"][b].numpy()})
                if len(rows) >= N_ROWS:
                    break
    finally:
        for h in hs:
            h.remove()
    return rows[:N_ROWS]


def targets(row):
    """Image-token positions of one row and their targets."""
    m, att = row["mids"], row["att"]
    idx, tg = [], []
    k, run, prev = -1, 0, 0
    for i in range(len(m)):
        if att[i] == 0:
            continue
        if m[i] > 0:
            if m[i] != prev:
                k += 1
                run = 0
            idx.append(i)
            tg.append((run // 14, run % 14, run, k, int(row["pos"][i])))
            run += 1
        prev = m[i]
    tg = np.array(tg)
    assert len(idx) == 980 and (np.bincount(tg[:, 3]) == 196).all(), (len(idx), np.bincount(tg[:, 3]))
    return np.array(idx), tg


def ridge_fit(X, Y, lam):
    n, d = X.shape
    A = X.T @ X + lam * n * np.eye(d)
    return np.linalg.solve(A, X.T @ Y)


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def probe(feat_rows, tg_rows, rng, shuffle=False):
    def stack(sl):
        return np.concatenate(feat_rows[sl]).astype(np.float64), np.concatenate(tg_rows[sl]).astype(np.float64)
    Xf, Yf = stack(FIT)
    Xs, Ys = stack(SEL)
    Xt, Yt = stack(TEST)
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    Xf, Xs, Xt = ((x - mu) / sd for x in (Xf, Xs, Xt))
    Xf, Xs, Xt = (np.hstack([x, np.ones((len(x), 1))]) for x in (Xf, Xs, Xt))
    if shuffle:
        Yf = Yf[rng.permutation(len(Yf))]
    names = ["row", "col", "block_index", "block_order", "position_id"]
    res = {}
    for j, name in enumerate(names):
        best = None
        for lam in LAMBDAS:
            W = ridge_fit(Xf, Yf[:, j], lam)
            s = r2(Ys[:, j], Xs @ W)
            if best is None or s > best[0]:
                best = (s, lam, W)
        res[name] = {"r2_test": r2(Yt[:, j], Xt @ best[2]), "lambda": best[1],
                     "edge": best[1] in (LAMBDAS[0], LAMBDAS[-1])}
        if name in ("row", "col"):
            onehot = np.eye(14)[Yf[:, j].astype(int)]
            bestc = None
            for lam in LAMBDAS:
                W = ridge_fit(Xf, onehot, lam)
                acc = float(((Xs @ W).argmax(1) == Ys[:, j]).mean())
                if bestc is None or acc > bestc[0]:
                    bestc = (acc, lam, W)
            res[name]["acc_test"] = float(((Xt @ bestc[2]).argmax(1) == Yt[:, j]).mean())
            res[name]["acc_lambda"] = bestc[1]
            res[name]["acc_edge"] = bestc[1] in (LAMBDAS[0], LAMBDAS[-1])
            res[name]["acc_chance_majority"] = float(np.bincount(Yt[:, j].astype(int)).max() / len(Yt))
    return res


def verdict(read, controls, key):
    r, a = read[key]["r2_test"], read[key]["acc_test"]
    cr = max(c[key]["r2_test"] for c in controls)
    ca = max(c[key]["acc_test"] for c in controls)
    sh = controls[-1][key]["r2_test"]  # the shuffled control is passed last
    if (r >= 0.10 and r >= cr + 0.10) or (a >= 0.143 and a >= ca + 0.05):
        return "encoded"
    if r <= sh + 0.02 and a <= ca + 0.02:
        return "not encoded"
    return "weak"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    name = torch.cuda.get_device_name(0)
    assert "TITAN X" in name, name
    _, cfg = G.build_model("eo_terramesh/arm_b10ctrxnc_vanilla", None, device="cpu")   # the rows' config only
    ds, loader = TF.eval_loader(cfg, num_workers=int(cfg.dataloader_num_workers), batch_size=BATCH)
    rng = np.random.default_rng(0)
    caps, tgs = {}, None
    for tag, mcfg, run, ck in MODELS:
        t0 = time.time()
        if ck is None:
            torch.manual_seed(0)
            model, _ = G.build_model(mcfg, None, device="cpu")
            model.to("cuda").eval()
        else:
            model, _, _ = build_temporal(mcfg, str(PH3 / run / ck))
        rows = capture(model, loader)
        idx_tg = [targets(r) for r in rows]
        tg = [t for _, t in idx_tg]
        if tgs is None:
            tgs = tg
        else:  # the same rows in the same order for every model
            assert all((a == b).all() for a, b in zip(tgs, tg))
        caps[tag] = {k: [r[k][i] for r, (i, _) in zip(rows, idx_tg)] for k in ("router_in", "router_out", "embed")}
        del model
        torch.cuda.empty_cache()
        print(f"{tag}: captured {len(rows)} rows in {time.time() - t0:.0f} s", flush=True)
    tgs = np.array(tgs, dtype=object)
    res = {"card": name, "n_rows": N_ROWS, "models": {}}
    unt = probe(np.array(caps["untrained"]["router_in"], dtype=object), tgs, rng)
    for tag in ("A42_3300", "A43_3300", "A42_990"):
        c = caps[tag]
        F = lambda k: np.array(c[k], dtype=object)  # noqa: E731
        read = probe(F("router_in"), tgs, rng)
        emb = probe(F("embed"), tgs, rng)
        shf = probe(F("router_in"), tgs, rng, shuffle=True)
        out = probe(F("router_out"), tgs, rng)
        out_shf = probe(F("router_out"), tgs, rng, shuffle=True)
        res["models"][tag] = {"router_in": read, "embed": emb, "untrained_router_in": unt, "shuffled": shf,
                              "router_out": out, "router_out_shuffled": out_shf,
                              "verdict_router_in": {k: verdict(read, [emb, unt, shf], k) for k in ("row", "col")},
                              "verdict_router_out": {k: verdict(out, [out_shf], k) for k in ("row", "col")}}
        print(tag, json.dumps({k: res["models"][tag][k] for k in ("verdict_router_in", "verdict_router_out")}),
              flush=True)
    (OUT / "probe.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "probe.json")


if __name__ == "__main__":
    sys.exit(main())
