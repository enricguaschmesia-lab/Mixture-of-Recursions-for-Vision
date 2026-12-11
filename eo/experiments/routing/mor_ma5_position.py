"""Paper C, MoR analyses, M-A5 (a) and (b): does each modality's router input carry the token's row and column, and
does the router use it? And where does layer 0 write the position: in its attention output, or only after its MLP?
(`.venv`; `capture` on the GTX Titan X at fp32, one model per process; `probe` on CPU.)

Written 2026-12-10 23:44 CET, before any of its numbers (docs plans/paper_c_mor_analyses.md, M-A5 (a)-(b); Q1 is
mor_meeting_q1_router_position_probe.py, whose probe and rule this reuses).

MODELS. A42, A43 (learned router) and R42 (random router) at checkpoints 990, 1980 and 3300, built as M-A1 built them
(`build_temporal`, the frozen tree tree_mxg), and an untrained model (`eo_mor_mx/a_mx`, torch.manual_seed(0)).
ROWS. Q1's and M-A1's: the first 256 of E1's held-out rows in loader order. Image tokens only, input frame, 980 a row.
FROM THE CODE: layer 0 is a plain pre-norm Llama layer, h1 = e + attn(norm(e)), x1 = h1 + mlp(norm(h1)); the router
(temperature 1.0) reads x1, which is the shared block's input. e (the embedding) has no position; the MLP acts per
token. So any position in x1 enters through attention; the question in (b) is whether attention's output already
carries it linearly or whether the MLP makes it linear.

CAPTURE (per model): e, attn's output, mlp's output and x1 at every position, fp16. Checks: x1 equals M-A1's stored
router input on the same card (learned and random runs; the untrained model has none), and x1 = e + attn + mlp to
fp32 rounding (relative max error <= 1e-3). SHIFT CONTROL (A42@3300 and the untrained model): every position id
+1000. RoPE sees only differences, so attn and x1 must not change beyond rounding (relative max difference <= 1e-3);
if they do, (b) is VOID.

PROBE: Q1's ridge (standardised features plus a constant; rows 0-127 fit, 128-191 choose lambda from
n x {1e-4 .. 10}, 192-255 test; endpoint choices flagged "edge"). Targets: the patch row and column (0-13), as R^2 and
as the 14-way accuracy of a one-vs-rest ridge. Read pooled over the five slots and per slot (S2L2A, S1, DEM, NDVI,
LULC; a slot's fit, selection and test use only its own tokens).
  Features: x1 (the router's input), h1 = e + attn, attn, mlp, e; the untrained model's x1; x1 with the fit targets
  permuted (shuffled); the router's 3 logits from M-A1's capture (A42 and A43), with their own shuffled control.
GATE: the pooled x1 at A42@3300, A43@3300 and A42@990 must reproduce Q1's row R^2 (0.46, 0.41, 0.21; Q1's probe.json)
within 0.02. Otherwise nothing here is read.

RULE (a), per slot and target (row, column). At each unit (A42 and A43 at 990, 1980 and 3300), Q1's rule:
  "encoded" if R^2 >= 0.10 and >= max(controls) + 0.10, or accuracy >= 0.143 and >= max(controls) + 0.05;
  "not encoded" if R^2 <= shuffled + 0.02 and accuracy <= max(controls) + 0.02; otherwise "weak".
  Controls for x1: e, the untrained x1, shuffled. For the logits: their shuffled control.
  A slot's verdict is the unit verdict if all six units agree, else "mixed" (shown unit by unit). R42's x1 is read by
  the same rule beside, at each save.
  PREDICTION (a signal): DEM's logits "encoded" or "weak" on A43, every other slot's logits "not encoded".
RULE (b), on the row, pooled (per slot beside), at each of the six units:
  "attention writes it"       R^2(h1) >= 0.10 and R^2(h1) >= 0.5 R^2(x1);
  "the MLP makes it readable" R^2(h1) < 0.10 and R^2(x1) >= 0.10;
  "absent"                    R^2(x1) < 0.10;  otherwise "mixed".
  The verdict holds if all six units agree; else "differs by unit". VOID if the shift control fails.
Outputs: /data/enric/reports/paper_c/mor_meeting/ma5/{feats/<model>.npz, probe.json, verdicts.md}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

TREE = os.environ.get("PROBE_TREE", "/data/enric/rcp_mormx/p2/tree_mxg")
OUT = Path("/data/enric/reports/paper_c/mor_meeting/ma5")
CAP = Path("/data/enric/reports/paper_c/mor_meeting/captures")
READ1 = Path("/data/enric/reports/mor_mix/read1")
Q1 = Path("/data/enric/reports/paper_c/mor_meeting/q1/probe.json")
W, PH3 = Path("/data/enric/runs/mor_ma1_weights"), Path("/data/enric/runs/pretrain/phase3")
RUNS = {"A42": (W / "mxa_m1_s42_20261208_0325", "eo_mor_mx/a_mx"),
        "A43": (W / "mxa_m2_s43_20261208_1608", "eo_mor_mx/a_mx_s43"),
        "R42": (PH3 / "mxr_m1_s42_20261208_1133", "eo_mor_mx/r_mx")}
ROWS_CONFIG = "eo_terramesh/arm_b10ctrxnc_vanilla"
SAVES = (990, 1980, 3300)
MODELS = [f"{r}_{c}" for r in RUNS for c in SAVES] + ["untrained"]
SHIFT_MODELS = ("A42_3300", "untrained")
N_ROWS, SHIFT = 256, 1000
FIT, SEL, TEST = slice(0, 128), slice(128, 192), slice(192, 256)
LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
SLOTS = ["S2L2A", "S1", "DEM", "NDVI", "LULC"]
SLOT_OF_MOD = {1: 0, 2: 1, 3: 1, 4: 2, 5: 3, 6: 4}


# ---------------------------------------------------------------- capture (GPU)
def cmd_capture(a):
    sys.path.insert(0, TREE)
    os.chdir(TREE)
    import torch
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as G
    from eo.scripts.eval_forgetting import build_temporal
    path = OUT / "feats" / f"{a.model}.npz"
    if path.exists():
        return print("skip", path)
    assert torch.cuda.device_count() == 1 and "TITAN X" in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)
    t0 = time.time()
    if a.model == "untrained":
        torch.manual_seed(0)
        model, _ = G.build_model("eo_mor_mx/a_mx", None, device="cpu")
        model.to("cuda").eval()
    else:
        run, ck = a.model.split("_")
        torch.manual_seed(42)
        model, _, _ = build_temporal(RUNS[run][1], str(RUNS[run][0] / f"checkpoint-{ck}"))
    _, cfg = G.build_model(ROWS_CONFIG, None, device="cpu")
    ds, loader = TF.eval_loader(cfg, num_workers=int(cfg.dataloader_num_workers))
    L0, L1 = model.model.layers[0], model.model.layers[1]
    got = {}
    hs = [model.get_input_embeddings().register_forward_hook(lambda _m, _i, o: got.__setitem__("e", o.detach())),
          L0.self_attn.register_forward_hook(lambda _m, _i, o: got.__setitem__("attn", o[0].detach())),
          L0.mlp.register_forward_hook(lambda _m, _i, o: got.__setitem__("mlp", o.detach())),
          L1.register_forward_pre_hook(lambda _m, i: got.__setitem__("x1", i[0].detach()))]
    acc = {k: [] for k in ("e", "attn", "mlp", "x1", "modality_ids", "input_ids", "attention_mask")}
    shift = {"attn": 0.0, "x1": 0.0} if a.model in SHIFT_MODELS else None
    sum_err, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            inputs = {k: batch[k].cuda() for k in ("input_ids", "attention_mask", "position_ids")}
            got.clear()
            model(**inputs)
            e, at, ml, x1 = (got[k].float() for k in ("e", "attn", "mlp", "x1"))
            err = float((x1 - (e + at + ml)).abs().max() / x1.abs().max())
            sum_err = max(sum_err, err)
            if shift is not None:
                base = {"attn": at.clone(), "x1": x1.clone()}
                got.clear()
                model(**(inputs | {"position_ids": inputs["position_ids"] + SHIFT}))
                for k in ("attn", "x1"):
                    sh = got[k].float()
                    shift[k] = max(shift[k], float((sh - base[k]).abs().max() / base[k].abs().max()))
            for k, v in (("e", e), ("attn", at), ("mlp", ml), ("x1", x1)):
                acc[k].append(v.cpu().numpy().astype(np.float16))
            for k in ("modality_ids", "input_ids", "attention_mask"):
                acc[k].append(batch[k].numpy().astype(np.int32))
            n += len(batch["input_ids"])
            if n >= N_ROWS:
                break
    for h in hs:
        h.remove()
    arr = {k: np.concatenate(v)[:N_ROWS] for k, v in acc.items()}
    meta = {"model": a.model, "card": torch.cuda.get_device_name(0), "seconds": round(time.time() - t0),
            "x1_sum_rel_err": sum_err, "shift_rel_diff": shift, "x1_equals_states": None}
    if a.model != "untrained":
        st = np.load(CAP / run / f"checkpoint-{ck}" / "fp32" / "states.npz")
        assert np.array_equal(st["input_ids"], arr["input_ids"]), "rows differ from M-A1's states"
        meta["x1_equals_states"] = bool(np.array_equal(st["router_in"], arr["x1"]))
        meta["x1_states_max_abs_diff"] = float(np.abs(st["router_in"].astype(np.float32)
                                                      - arr["x1"].astype(np.float32)).max())
    assert np.isfinite(arr["x1"]).all() and np.isfinite(arr["mlp"]).all(), "fp16 storage overflowed"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.npz")
    np.savez(tmp, **arr)
    tmp.rename(path)
    path.with_suffix(".json").write_text(json.dumps(meta) + "\n")
    print(a.model, json.dumps(meta), flush=True)


# ---------------------------------------------------------------- probe (CPU)
def image_index(mods, att):
    """[R, L] -> per row, the 980 image positions, their slot, row and column."""
    out = []
    for r in range(mods.shape[0]):
        idx, slot, rr, cc = [], [], [], []
        k, run, prev = -1, 0, 0
        for i in range(mods.shape[1]):
            if att[r, i] == 0:
                continue
            m = int(mods[r, i])
            if m > 0:
                if m != prev:
                    run = 0
                idx.append(i); slot.append(SLOT_OF_MOD[m]); rr.append(run // 14); cc.append(run % 14)
                run += 1
            prev = m
        assert len(idx) == 980, (r, len(idx))
        out.append((np.array(idx), np.array(slot), np.array(rr), np.array(cc)))
    return out


def ridge_all(Xf, Yf, Xs, Ys, Xt, Yt):
    """Q1's probe for both targets at once, from shared X^T X. Y columns: row, col."""
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    Xf, Xs, Xt = ((x - mu) / sd for x in (Xf, Xs, Xt))
    Xf, Xs, Xt = (np.hstack([x, np.ones((len(x), 1))]) for x in (Xf, Xs, Xt))
    n, d = Xf.shape
    G = Xf.T @ Xf
    oh = [np.eye(14)[Yf[:, j].astype(int)] for j in range(2)]
    B = Xf.T @ np.hstack([Yf, oh[0], oh[1]])
    sols = {lam: np.linalg.solve(G + lam * n * np.eye(d), B) for lam in LAMBDAS}

    def r2(y, p):
        return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())

    res = {}
    for j, name in enumerate(("row", "col")):
        sel = {lam: r2(Ys[:, j], Xs @ W[:, j]) for lam, W in sols.items()}
        lb = max(sel, key=sel.get)
        cols = slice(2 + 14 * j, 2 + 14 * (j + 1))
        sela = {lam: float(((Xs @ W[:, cols]).argmax(1) == Ys[:, j]).mean()) for lam, W in sols.items()}
        la = max(sela, key=sela.get)
        res[name] = {"r2_test": r2(Yt[:, j], Xt @ sols[lb][:, j]), "lambda": lb, "edge": lb in (LAMBDAS[0], LAMBDAS[-1]),
                     "acc_test": float(((Xt @ sols[la][:, cols]).argmax(1) == Yt[:, j]).mean()), "acc_lambda": la,
                     "acc_edge": la in (LAMBDAS[0], LAMBDAS[-1])}
    return res


def probe_feature(F, ix, rng, shuffle=False):
    """F [256, L, d] -> {pooled, slot: probe}."""
    rows = []
    for r, (idx, slot, rr, cc) in enumerate(ix):
        rows.append((F[r, idx].astype(np.float64), slot, np.stack([rr, cc], 1).astype(np.float64)))
    out = {}
    for key in ["pooled"] + SLOTS:
        def stack(sl):
            X, Y = [], []
            for x, s, y in rows[sl]:
                m = np.ones(len(s), bool) if key == "pooled" else s == SLOTS.index(key)
                X.append(x[m]); Y.append(y[m])
            return np.concatenate(X), np.concatenate(Y)
        (Xf, Yf), (Xs, Ys), (Xt, Yt) = stack(FIT), stack(SEL), stack(TEST)
        if shuffle:
            Yf = Yf[rng.permutation(len(Yf))]
        out[key] = ridge_all(Xf, Yf, Xs, Ys, Xt, Yt)
    return out


def verdict(read, controls, shuffled, t):
    r, a = read[t]["r2_test"], read[t]["acc_test"]
    cr = max(c[t]["r2_test"] for c in controls)
    ca = max(c[t]["acc_test"] for c in controls)
    if (r >= 0.10 and r >= cr + 0.10) or (a >= 0.143 and a >= ca + 0.05):
        return "encoded"
    if r <= shuffled[t]["r2_test"] + 0.02 and a <= ca + 0.02:
        return "not encoded"
    return "weak"


def rule_b(p):
    h1, x1 = p["h1"]["row"]["r2_test"], p["x1"]["row"]["r2_test"]
    if x1 < 0.10:
        return "absent"
    if h1 >= 0.10 and h1 >= 0.5 * x1:
        return "attention writes it"
    if h1 < 0.10:
        return "the MLP makes it readable"
    return "mixed"


def agree(vs):
    return vs[0] if len(set(vs)) == 1 else None


def cmd_probe(_a):
    t0 = time.time()
    rng = np.random.default_rng(0)
    metas = {m: json.loads((OUT / "feats" / f"{m}.json").read_text()) for m in MODELS}
    res = {"meta": {"written": "2026-12-10 23:44 CET", "captures": metas}, "models": {}}
    ix = None
    for m in MODELS:
        z = np.load(OUT / "feats" / f"{m}.npz")
        cur = image_index(z["modality_ids"], z["attention_mask"])
        if ix is None:
            ix, ids0 = cur, z["input_ids"]
        assert np.array_equal(z["input_ids"], ids0), "rows differ between models"
        e, at, ml, x1 = (z[k] for k in ("e", "attn", "mlp", "x1"))
        h1 = (e.astype(np.float32) + at.astype(np.float32))
        feats = {"x1": x1, "h1": h1, "attn": at, "mlp": ml, "e": e}
        r = {k: probe_feature(v, ix, rng) for k, v in feats.items()}
        r["shuffled"] = probe_feature(x1, ix, rng, shuffle=True)
        run = m.split("_")[0]
        if run in ("A42", "A43"):
            ck = m.split("_")[1]
            lg = np.load(CAP / run / f"checkpoint-{ck}" / "fp32" / "router.npz")["logits"][:N_ROWS]
            lab = np.load(READ1 / "e1_fp32" / f"e1_{run}" / "checkpoint-3300" / "tokens_router.npz")["label"][:N_ROWS]
            sc = lab[:, :-1] >= 0   # delimiters carry label -1 (unscored); every scored position must match
            assert np.array_equal(lab[:, :-1][sc], ids0[:, 1:lab.shape[1]][sc]), "router.npz rows are not the states' rows"
            lgp = np.zeros((N_ROWS, ids0.shape[1], 3), np.float32)
            lgp[:, :lg.shape[1]] = lg
            r["logits"] = probe_feature(lgp, ix, rng)
            r["logits_shuffled"] = probe_feature(lgp, ix, rng, shuffle=True)
        res["models"][m] = r
        print(m, round(time.time() - t0), "s", flush=True)
    U = res["models"]["untrained"]["x1"]
    q1 = json.loads(Q1.read_text())["models"]
    gate = {f"{t}": {"q1": q1[t]["router_in"]["row"]["r2_test"], "here": res["models"][t]["x1"]["pooled"]["row"]["r2_test"]}
            for t in ("A42_3300", "A43_3300", "A42_990")}
    for g in gate.values():
        g["pass"] = abs(g["q1"] - g["here"]) <= 0.02
    shift_ok = all(metas[m]["shift_rel_diff"] is not None and max(metas[m]["shift_rel_diff"].values()) <= 1e-3
                   for m in SHIFT_MODELS)
    res["gate_q1"], res["shift_ok"] = gate, shift_ok
    gate_ok = all(g["pass"] for g in gate.values())
    V = {"a": {}, "b": {}}
    units = [f"{r}_{c}" for r in ("A42", "A43") for c in SAVES]
    for key in ["pooled"] + SLOTS:
        for t in ("row", "col"):
            for feat in ("x1", "logits"):
                per = {}
                for u in units:
                    p = res["models"][u]
                    if feat == "x1":
                        per[u] = verdict(p["x1"][key], [p["e"][key], U[key], p["shuffled"][key]], p["shuffled"][key], t)
                    else:
                        per[u] = verdict(p["logits"][key], [p["logits_shuffled"][key]], p["logits_shuffled"][key], t)
                v = agree(list(per.values())) or "mixed"
                if not gate_ok:
                    v = "void (Q1 gate)"
                V["a"][f"{feat}|{key}|{t}"] = {"verdict": v, "units": per,
                                              "r2": {u: round(res["models"][u][feat][key][t]["r2_test"], 4) for u in units},
                                              "acc": {u: round(res["models"][u][feat][key][t]["acc_test"], 4) for u in units}}
            pr = {}
            for c in SAVES:
                p = res["models"][f"R42_{c}"]
                pr[c] = verdict(p["x1"][key], [p["e"][key], U[key], p["shuffled"][key]], p["shuffled"][key], t)
            V["a"][f"R42_x1|{key}|{t}"] = {"units": pr, "r2": {c: round(res["models"][f"R42_{c}"]["x1"][key][t]["r2_test"], 4)
                                                                for c in SAVES}}
        per = {u: rule_b({f: res["models"][u][f][key] for f in ("h1", "x1")}) for u in units}
        v = agree(list(per.values())) or "differs by unit"
        if not shift_ok or not gate_ok:
            v = "void (" + ("shift control" if not shift_ok else "Q1 gate") + ")"
        V["b"][key] = {"verdict": v, "units": per,
                       "r2_row": {u: {f: round(res["models"][u][f][key]["row"]["r2_test"], 4)
                                      for f in ("x1", "h1", "attn", "mlp", "e")} for u in units},
                       "r2_row_R42": {c: {f: round(res["models"][f"R42_{c}"][f][key]["row"]["r2_test"], 4)
                                          for f in ("x1", "h1", "attn", "mlp")} for c in SAVES},
                       "r2_row_untrained": {f: round(res["models"]["untrained"][f][key]["row"]["r2_test"], 4)
                                            for f in ("x1", "h1", "attn", "mlp")}}
    res["verdicts"] = V
    res["meta"]["ran"] = time.strftime("%F %T")
    (OUT / "probe.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    lines = [f"# M-A5 (a)-(b) ({res['meta']['ran']})", "", f"Q1 gate: {gate}", f"shift control ok: {shift_ok}", ""]
    for part in ("a", "b"):
        lines.append(f"## ({part})")
        for k, v in V[part].items():
            lines.append(f"- {k}: **{v.get('verdict', '')}**  " + json.dumps({x: y for x, y in v.items() if x != "verdict"}))
        lines.append("")
    (OUT / "verdicts.md").write_text("\n".join(lines))
    print("wrote", OUT, round(time.time() - t0), "s")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("capture"); c.add_argument("--model", choices=MODELS, required=True)
    sp.add_parser("probe")
    a = ap.parse_args()
    return cmd_capture(a) if a.cmd == "capture" else cmd_probe(a)


if __name__ == "__main__":
    sys.exit(main())
