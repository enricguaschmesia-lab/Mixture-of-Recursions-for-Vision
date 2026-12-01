#!/usr/bin/env python
"""A4 Step 6b: a linear probe of the frozen pilot base on BEN v2 (`.venv`; the A4 plan's Step 6b, pre-registered
2026-12-01 09:54, before any feature or number).

    python eo/experiments/bigearthnet/benv2_probe.py features   # GPU (GTX Titan X): the checks, then the features
    python eo/experiments/bigearthnet/benv2_probe.py fit        # the probes, the selection, the read by the rule
    python eo/experiments/bigearthnet/benv2_probe.py selftest   # the rule's branches, CPU

Question: does the frozen base hold more about BEN v2's labels than the fine-tuned decoder reads (the final
configuration's val macro F1, 63.53 for S2 and 63.84 for S1+S2)?

Features: the pilot's checkpoint-2960, built as eval_ben.py --checkpoint none builds it from eo_ben/benv2_t6_t3, at
fp32. Input: the final configuration's prompt without BO_BEN (the date block first, then S2, or S2 then S1, at the
lattice positions). HF's hidden_states LAYERS (0 = the embeddings, i = the residual stream after i blocks, 29 = the
final norm's output), pooled two ways: the mean over the image tokens, and the state at the last position (the last
block's EO). Train and val only: the test split is never loaded.

Probe: 19 logistic regressions (mean BCE + lam |W|^2 / 2, full-batch L-BFGS) on features standardized by the
training part's mean and SD. Per row, (layer, pooling, lam) is chosen on a dev split of 2,000 train patches (seed 0),
fitted on the other 18,000; then refitted on all 20,000 and read once on val: macro F1 of sigmoid(logits) > 0.5.

Outputs: /data/enric/reports/benv2/step6b/{gate.json, feats/<cond>_<role>.npz, read.json, read.md}.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from eo.data import ben_vocab as V1  # noqa: E402  (INPUT_MODALITIES: the source -> modality names)
from eo.data.ben_dataset import DATE_WIDTH, INPUT_WIDTH, TOKENS_PER_SAMPLE, _COND_INPUTS, from_config  # noqa: E402
from eo.eval import ben as E  # noqa: E402

CONFIG = "eo_ben/benv2_t6_t3"
BASE = "/data/enric/runs/pretrain/a4_ben/base/b10cltrxnct_ckpt2960"
OUT = Path("/data/enric/reports/benv2/step6b")
STEP6 = Path("/data/enric/reports/benv2/step6")
FINAL_RUN = "a4bt6_s42_20261130_1423"
# The final configuration's val scores (rule (c)'s K per row), read from the decode files below.
FINAL_FILES = {"S2": STEP6 / "val_k/k64" / FINAL_RUN / "checkpoint-3443/val/S2.json",
               "S1S2": STEP6 / "val" / FINAL_RUN / "checkpoint-3756/val/S1S2.json"}
LAYERS = (0, 5, 10, 15, 20, 25, 29)
POOLS = ("mean", "last")
LAMS = (1e-4, 1e-3, 1e-2, 1e-1)
CONDS = ("S2", "S1S2")
N_DEV, DEV_SEED = 2000, 0
BAND = 3.0                       # the rule's +-3 points
CTRL_PERM_MAX = 10.0             # the label-permutation control must read at most this
CTRL_WRONG_GAP = 20.0            # the wrong-input control must read at least this far below P
DET_TOL, DET_CTRL_MIN = 1e-4, 1e-2


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def commit() -> str:
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip()


def multi_hot(masks: np.ndarray) -> np.ndarray:
    masks = np.asarray(masks, np.int64)
    if (masks < 0).any():
        raise RuntimeError("an unlabelled row among the probe's rows")
    return ((masks[:, None] >> np.arange(V1.N_CLASSES)) & 1).astype(bool)


def image_index(cond: str) -> np.ndarray:
    """Positions of the image tokens in the probe's input: the date block, then each input's BO body EO."""
    n_in = len(_COND_INPUTS[cond])
    return np.array([DATE_WIDTH + k * INPUT_WIDTH + 1 + j for k in range(n_in) for j in range(TOKENS_PER_SAMPLE)])


def probe_input(ds, pos: int, cond: str):
    """The final configuration's decode prompt for example `pos`, without its trailing BO_BEN."""
    ids, pp = ds.prompt(pos, cond), ds.prompt_positions(pos, cond)
    if pp is None:
        raise RuntimeError("no date input: the probe reads the final configuration's prompt, which has one")
    if int(ids[-1]) != ds.V.BO_BEN or ids.shape != pp.shape:
        raise RuntimeError("the prompt does not end with BO_BEN, or its positions do not match it")
    return ids[:-1], pp[:-1]


# ------------------------------------------------------------------ features (GPU)
def build(dev="cuda"):
    from eo.finetune.init import build_finetuned
    model, cfg = build_finetuned(CONFIG, None, device=dev, overrides=[f"finetune.init_from={BASE}"])
    lm = model.model
    if type(lm).__name__ != "LlamaModel":
        raise RuntimeError(f"expected the base's LlamaModel, got {type(lm).__name__}")
    if int(model.config.num_hidden_layers) + 1 <= max(LAYERS):
        raise RuntimeError("LAYERS beyond the model's hidden_states")
    return model, lm, cfg


@torch.no_grad()
def pooled(lm, ids: torch.Tensor, pos: torch.Tensor, img: np.ndarray):
    out = lm(input_ids=ids, position_ids=pos, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    if len(hs) != lm.config.num_hidden_layers + 1:
        raise RuntimeError(f"{len(hs)} hidden states for {lm.config.num_hidden_layers} blocks")
    it = torch.as_tensor(img, device=ids.device)
    mean = torch.stack([hs[l].index_select(1, it).mean(1) for l in LAYERS], 1)
    last = torch.stack([hs[l][:, -1] for l in LAYERS], 1)
    return mean.float().cpu().numpy(), last.float().cpu().numpy()


def extract(lm, ds, cond: str, positions: np.ndarray, batch: int, dev: str, every: int = 0):
    img = image_index(cond)
    means, lasts = [], []
    t0 = time.time()
    for b0 in range(0, len(positions), batch):
        pairs = [probe_input(ds, int(p), cond) for p in positions[b0:b0 + batch]]
        ids = torch.stack([a for a, _ in pairs]).to(dev)
        pos = torch.stack([b for _, b in pairs]).to(dev)
        m, l = pooled(lm, ids, pos, img)
        if not (np.isfinite(m).all() and np.isfinite(l).all()):
            raise RuntimeError(f"non-finite features at batch {b0}")
        means.append(m)
        lasts.append(l)
        if every and (b0 // batch) % every == 0:
            done = b0 + len(pairs)
            log(f"  {cond} {done}/{len(positions)} ({done / max(time.time() - t0, 1e-9):.1f} patches/s)")
    return np.concatenate(means), np.concatenate(lasts)


def gate(lm, cfg, idx, dev):
    """The plan's input and feature checks, each with a control that must fail. Before any feature is kept."""
    res = {}
    val = {c: from_config(cfg, "val", condition=c, index=idx) for c in CONDS}
    # positions: the pooled ones hold exactly the image tokens; shifted by one, a BO or EO enters
    for c in CONDS:
        ds = val[c]
        ids = probe_input(ds, 0, c)[0].numpy()
        img = image_index(c)
        ranges, markers = [], set()
        for src in _COND_INPUTS[c]:
            info = ds.V.get_modality(V1.INPUT_MODALITIES[src])
            ranges.append((info.codebook_offset, info.codebook_offset + info.codebook_size))
            markers |= {info.bo_id, info.eo_id}

        def in_ranges(x):
            return bool(all(any(lo <= int(t) < hi for lo, hi in ranges) for t in x))
        rest = np.setdiff1d(np.arange(len(ids)), img)
        date_ok = len(rest) == DATE_WIDTH + 2 * len(_COND_INPUTS[c]) and \
            set(int(t) for t in ids[rest[DATE_WIDTH:]]) == markers
        ctrl = in_ranges(ids[np.clip(img + 1, 0, len(ids) - 1)])
        res[f"positions_{c}"] = {"pass": in_ranges(ids[img]) and date_ok, "control_shift1_passes": ctrl,
                                 "n_image": int(len(img)), "length": int(len(ids))}
    # the probe's prompt equals the fine-tune's input tokens and positions, row for row; another row's does not
    for c in CONDS:
        tr = from_config(cfg, "train", condition=c, index=idx)
        ok, ctrl = True, True
        for p in range(8):
            ids, pp = probe_input(tr, p, c)
            ex = tr[p]
            n = len(ids)
            ok &= bool(torch.equal(ex["input_ids"][:n], ids) and torch.equal(ex["position_ids"][:n], pp))
            other = probe_input(tr, p + 1, c)[0]
            ctrl &= bool(torch.equal(ex["input_ids"][:n], other))
        res[f"prompt_equals_finetune_input_{c}"] = {"pass": ok, "control_other_row_passes": ctrl}
    # val truth equals the Step 6 decodes' truth on the same rows; shifted by one row, it does not
    for c in CONDS:
        ds = val[c]
        y = multi_hot(ds.labels19[ds.rows])
        z = np.load(str(FINAL_FILES[c]).replace(".json", ".npz"))
        at = {int(r): i for i, r in enumerate(ds.rows)}
        ii = np.array([at[int(r)] for r in z["rows"]])
        res[f"truth_{c}"] = {"pass": bool(len(ii) == len(ds.rows) and (y[ii] == z["truth"]).all()),
                             "control_shift1_passes": bool((np.roll(y, 1, 0)[ii] == z["truth"]).all()),
                             "n": int(len(ii))}
    # determinism: 64 val patches at batch 8 and at batch 64 agree; 64 other patches do not
    ds = val["S1S2"]
    a8 = extract(lm, ds, "S1S2", np.arange(64), 8, dev)
    a64 = extract(lm, ds, "S1S2", np.arange(64), 64, dev)
    b64 = extract(lm, ds, "S1S2", np.arange(64, 128), 64, dev)

    def rel(x, y):
        return float(max(np.abs(x[k] - y[k]).max() / np.abs(y[k]).max() for k in range(2)))
    d, dc = rel(a8, a64), rel(b64, a64)
    res["determinism"] = {"pass": d <= DET_TOL, "rel_diff": d, "control_rel_diff": dc,
                          "control_passes": dc <= DET_TOL, "control_min": DET_CTRL_MIN, "control_ok": dc >= DET_CTRL_MIN}
    fails = [k for k, v in res.items() if not v["pass"]
             or v.get("control_shift1_passes") or v.get("control_other_row_passes") or v.get("control_passes")
             or v.get("control_ok") is False]
    return res, fails


def cmd_features(a):
    dev = "cuda"
    gpu = torch.cuda.get_device_name(0)
    if "GTX TITAN X" not in gpu:
        sys.exit(f"refusing {gpu!r}: the probe runs on the GTX Titan X (the TITAN V stalls under load)")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.joinpath("feats").mkdir(parents=True, exist_ok=True)
    model, lm, cfg = build(dev)
    idx = from_config(cfg, "val", condition="S2").index_frame
    meta = {"config": CONFIG, "base": BASE, "base_weights_sha256": json.loads((Path(BASE) / "continued.json")
                                                                            .read_text()).get("weights_sha256"),
            "layers": LAYERS, "pools": POOLS, "gpu": gpu, "dtype": "fp32", "fork_commit": commit(),
            "torch": torch.__version__, "date_mode": cfg.ben.date, "vocab_size": int(model.config.vocab_size)}
    log("gate:", json.dumps(meta))
    res, fails = gate(lm, cfg, idx, dev)
    (OUT / "gate.json").write_text(json.dumps({"meta": meta, "checks": res, "fails": fails}, indent=1) + "\n")
    for k, v in res.items():
        log(f"  {k}: {v}")
    if fails:
        sys.exit(f"gate FAILED: {fails}; no features written")
    log("gate passes; extracting")
    for c in CONDS:
        for role in ("train", "val"):
            f = OUT / "feats" / f"{c}_{role}.npz"
            if f.exists():
                log(f"[skip] {f}")
                continue
            ds = from_config(cfg, role, condition=c, index=idx)
            t0 = time.time()
            mean, last = extract(lm, ds, c, np.arange(len(ds)), a.batch, dev, every=50)
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez(tmp, rows=ds.rows, y=multi_hot(ds.labels19[ds.rows]), mean=mean, last=last,
                     meta=json.dumps({**meta, "cond": c, "role": role, "seconds": time.time() - t0}))
            tmp.rename(f)
            log(f"wrote {f}: {mean.shape} in {time.time() - t0:.0f} s")
    log("features done")


# ------------------------------------------------------------------ the probes
def standardize(fit_x: np.ndarray, *others):
    mu, sd = fit_x.mean(0), fit_x.std(0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    return [(x - mu) / sd for x in (fit_x,) + others]


def fit_logreg(x, y, lam, dev, iters=300):
    X = torch.as_tensor(x, dtype=torch.float32, device=dev)
    Y = torch.as_tensor(y, dtype=torch.float32, device=dev)
    W = torch.zeros(X.shape[1], Y.shape[1], device=dev, requires_grad=True)
    p = Y.mean(0).clamp(1e-4, 1 - 1e-4)
    b = torch.log(p / (1 - p)).clone().requires_grad_(True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, tolerance_grad=1e-6, tolerance_change=1e-9,
                            history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(X @ W + b, Y) + 0.5 * lam * (W * W).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def scores(W, b, x, dev) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(torch.as_tensor(x, dtype=torch.float32, device=dev) @ W + b).cpu().numpy()


def f1(y, s) -> float:
    return 100.0 * E.f1_macro_tm(y, s > 0.5)["macro_f1"]


def mlp_probe(x_fit, y_fit, x_dev, y_dev, x_all, y_all, x_val, dev, epochs=60, seed=0):
    """Beside, not deciding: one hidden layer of 1,024, the epoch chosen on dev, then refitted on all of train."""
    def run(x, y, n_ep, x_eval=None, y_eval=None):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 1024), torch.nn.GELU(), torch.nn.Dropout(0.1),
                                  torch.nn.Linear(1024, y.shape[1])).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        X = torch.as_tensor(x, dtype=torch.float32, device=dev)
        Y = torch.as_tensor(y, dtype=torch.float32, device=dev)
        g = torch.Generator(device="cpu").manual_seed(seed)
        curve = []
        for ep in range(n_ep):
            net.train()
            for ib in torch.randperm(len(X), generator=g).split(256):
                ib = ib.to(dev)
                opt.zero_grad()
                F.binary_cross_entropy_with_logits(net(X[ib]), Y[ib]).backward()
                opt.step()
            if x_eval is not None:
                net.eval()
                with torch.no_grad():
                    s = torch.sigmoid(net(torch.as_tensor(x_eval, dtype=torch.float32, device=dev))).cpu().numpy()
                curve.append(f1(y_eval, s))
        return net, curve
    _, curve = run(x_fit, y_fit, epochs, x_dev, y_dev)
    best = int(np.argmax(curve)) + 1
    net, _ = run(x_all, y_all, best)
    net.eval()
    with torch.no_grad():
        s = torch.sigmoid(net(torch.as_tensor(x_val, dtype=torch.float32, device=dev))).cpu().numpy()
    return {"dev_curve": curve, "epochs": best, "dev_best": float(max(curve))}, s


def verdict(delta: dict) -> dict:
    def band(x):
        return "A" if x >= BAND else ("C" if x <= -BAND else "B")
    bands = {r: band(x) for r, x in delta.items()}
    say = {"A": "(A) the base holds more than the fine-tune reads: item 95's option (b), a second disclosed search "
                "aimed at the fine-tuning and the decoding",
           "B": "(B) level: the gap is upstream of the fine-tuning (the tokens or the base): option (a), report the "
                "row as it is",
           "C": "(C) the fine-tune reads more than a linear probe, so the gap is upstream too: option (a)"}
    if len(set(bands.values())) == 1:
        return {"bands": bands, "verdict": bands["S2"], "reading": say[bands["S2"]]}
    return {"bands": bands, "verdict": "mixed",
            "reading": "rows disagree: each is read on its own, and the probe proposes nothing alone"}


def cmd_selftest(a):
    cases = [({"S2": 3.0, "S1S2": 5.0}, "A"), ({"S2": 2.99, "S1S2": -2.99}, "B"), ({"S2": -3.0, "S1S2": -7.0}, "C"),
             ({"S2": 3.5, "S1S2": 0.0}, "mixed"), ({"S2": -3.1, "S1S2": 1.0}, "mixed"), ({"S2": 0.0, "S1S2": 0.0}, "B")]
    for d, want in cases:
        got = verdict(d)["verdict"]
        assert got == want, (d, got, want)
    y = np.array([[1, 0], [0, 1], [1, 1]], bool)
    assert f1(y, y.astype(float)) == 100.0 and f1(y, np.zeros_like(y, float)) == 0.0
    print(f"selftest: {len(cases)} verdict branches and the scorer pass")


def cmd_fit(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and "GTX TITAN X" not in torch.cuda.get_device_name(0):
        sys.exit(f"refusing {torch.cuda.get_device_name(0)!r}")
    torch.backends.cuda.matmul.allow_tf32 = False
    final = {c: 100.0 * json.loads(FINAL_FILES[c].read_text())["marginal_macro_f1_at_0.5"] for c in CONDS}
    read = {"rule": "docs plan a4_ben_v2.md, Step 6b, pre-registered 2026-12-01 09:54", "final": final,
            "final_files": {c: str(f) for c, f in FINAL_FILES.items()}, "rows": {}, "problems": [],
            "fork_commit": commit(), "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"}
    from eo.ben.labels import NEW_LABELS
    for c in CONDS:
        tr, va = ({k: v for k, v in np.load(OUT / "feats" / f"{c}_{r}.npz").items() if k != "meta"}
                  for r in ("train", "val"))
        ytr, yva = tr["y"], va["y"]
        n = len(ytr)
        perm = np.random.default_rng(DEV_SEED).permutation(n)
        dv, ft = np.sort(perm[:N_DEV]), np.sort(perm[N_DEV:])
        cands, fits = [], {}
        t0 = time.time()
        for li, layer in enumerate(LAYERS):
            for pool in POOLS:
                xtr, xva = tr[pool][:, li], va[pool][:, li]
                x_ft, x_dv = standardize(xtr[ft], xtr[dv])
                devs = {}
                for lam in LAMS:
                    W, b = fit_logreg(x_ft, ytr[ft], lam, dev)
                    devs[lam] = f1(ytr[dv], scores(W, b, x_dv, dev))
                lam = max(LAMS, key=lambda l_: devs[l_])
                x_all, x_val = standardize(xtr, xva)
                W, b = fit_logreg(x_all, ytr, lam, dev)
                s_val = scores(W, b, x_val, dev)
                cands.append({"layer": layer, "pool": pool, "dev": devs, "lam": lam, "dev_best": devs[lam],
                              "val": f1(yva, s_val)})
                fits[(layer, pool)] = (W, b, s_val)
                log(f"{c} layer {layer:2d} {pool:4s}: dev {devs[lam]:.2f} (lam {lam:g})  val {cands[-1]['val']:.2f}")
        sel = max(cands, key=lambda d: d["dev_best"])
        li = LAYERS.index(sel["layer"])
        xtr, xva = tr[sel["pool"]][:, li], va[sel["pool"]][:, li]
        x_all, x_val = standardize(xtr, xva)
        W, b, s = fits[(sel["layer"], sel["pool"])]       # the selected candidate's own fit on all of train
        P = f1(yva, s)
        per = E.f1_macro_tm(yva, s > 0.5)
        maps = E.map_scores(yva, s)
        # controls
        yperm = ytr[np.random.default_rng(1).permutation(n)]
        Wp, bp = fit_logreg(x_all, yperm, sel["lam"], dev)
        c_perm = f1(yva, scores(Wp, bp, x_val, dev))
        c_wrong = f1(yva, scores(W, b, x_val[np.random.default_rng(2).permutation(len(x_val))], dev))
        ctrl = {"label_permutation": {"val": c_perm, "max": CTRL_PERM_MAX, "ok": c_perm <= CTRL_PERM_MAX},
                "wrong_input": {"val": c_wrong, "max": P - CTRL_WRONG_GAP, "ok": c_wrong <= P - CTRL_WRONG_GAP}}
        for k, v in ctrl.items():
            if not v["ok"]:
                read["problems"].append(f"{c}: control {k} reads {v['val']:.2f}, above its limit {v['max']:.2f}")
        # beside: the MLP on the selected features
        x_ft, x_dv = standardize(xtr[ft], xtr[dv])
        mlp, s_mlp = mlp_probe(x_ft, ytr[ft], x_dv, ytr[dv], x_all, ytr, x_val, dev)
        mlp["val"] = f1(yva, s_mlp)
        read["rows"][c] = {"selected": {k: sel[k] for k in ("layer", "pool", "lam", "dev_best")}, "P": P,
                           "delta": P - final[c], "candidates": cands, "controls": ctrl,
                           "per_class_f1": {NEW_LABELS[i]: 100 * v for i, v in enumerate(per["per_class_f1"])},
                           "micro_map": maps["micro_map"], "macro_map": maps["macro_map"], "mlp": mlp,
                           "n_train": int(n), "n_dev": N_DEV, "n_val": int(len(yva)), "seconds": time.time() - t0}
        log(f"{c}: P {P:.2f} (layer {sel['layer']}, {sel['pool']}, lam {sel['lam']:g}); final {final[c]:.2f}; "
            f"delta {P - final[c]:+.2f}; controls perm {c_perm:.2f}, wrong {c_wrong:.2f}; MLP {mlp['val']:.2f}")
    read.update(verdict({c: read["rows"][c]["delta"] for c in CONDS}))
    if read["problems"]:
        read["verdict_refused"] = True
    (OUT / "read.json").write_text(json.dumps(read, indent=1, default=float) + "\n")
    md = ["# BEN v2, A4 Step 6b: a linear probe of the frozen pilot base", "",
          f"Read by the rule pre-registered on 2026-12-01 at 09:54 (docs/plans/a4_ben_v2.md, Step 6b). Macro F1 at "
          f"0.5, all 4,000 val patches, in points. F is the final configuration's val score.", "",
          "| Row | P (layer, pooling, lam) | F | P - F | band | label-perm control | wrong-input control | MLP |",
          "|---|---|---|---|---|---|---|---|"]
    for c in CONDS:
        r = read["rows"][c]
        se = r["selected"]
        md.append(f"| {c} | {r['P']:.2f} ({se['layer']}, {se['pool']}, {se['lam']:g}) | {final[c]:.2f} | "
                  f"{r['delta']:+.2f} | {read['bands'][c]} | {r['controls']['label_permutation']['val']:.2f} | "
                  f"{r['controls']['wrong_input']['val']:.2f} | {r['mlp']['val']:.2f} |")
    md += ["", f"**Verdict:** {read['reading']}.", ""]
    if read["problems"]:
        md += ["**Problems (the verdict is refused until they are resolved):**"] + [f"- {p}" for p in read["problems"]]
    md += ["", "Every candidate (val at its dev-best lam):", "", "| Row | layer | pooling | dev | val |", "|---|---|---|---|---|"]
    for c in CONDS:
        for d in read["rows"][c]["candidates"]:
            md.append(f"| {c} | {d['layer']} | {d['pool']} | {d['dev_best']:.2f} | {d['val']:.2f} |")
    (OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["features", "fit", "selftest"])
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    {"features": cmd_features, "fit": cmd_fit, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
