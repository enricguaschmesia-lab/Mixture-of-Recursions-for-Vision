#!/usr/bin/env python
"""Paper C, cross-task consistency, Step 3b on TerraMind-B: is staying consistent with what one has written specific to
our decoder?

TerraMind's released generator feeds each output it writes into the next. From S1RTC tokens it writes S2L2A and NDVI in
both orders, on Step 3b's 256 rows, and the decoded pairs are read with Step 3b's own measure, floor and formula
against M1''s stored read (consistency_step3b.py, 11 Dec). M1' is not rerun. The rule is OUT/rule.md, fixed before any
TerraMind number; `generate`, `decode` and `read` refuse without it and its rule.sha256.

  TerraMind 1.0 base (terratorch), its released sampler (T 1, top-p 0.8, one decoding step an output), K = 4 samples a
  row and order. Seeds differ by order, sample and batch (tm_compare_eval seeds by batch alone, which would give the two
  orders' first outputs the same random numbers). Decoded as Step 3b decoded: s12_decoded_eval's DiVAE, clamp off, 50
  steps, batch 4, seed 0 a batch, each row at the same batch position, on the GTX Titan X.
  err_fixed is an output's err with TerraMesh's old +1000 DN offset undone (undo_s2, undo_ndvi). It is used per
  TerraMind sample, only where it is the lower, and only in the accuracy reading of outcome 2: never in E or R.

    mor    python consistency_step3b_tm.py gate [--cpu --rows 2]          (wiring: input tokens, visible tokens, swap)
    mor    python consistency_step3b_tm.py generate --order A|B --sample J [--smoke]
    mor    python consistency_step3b_tm.py decode --unit U                (U: {A,B}_{S2L2A,NDVI}_{0..3}, floor_*, smoke_*)
    .venv  python consistency_step3b_tm.py floor-gate                     (CPU: our floor equals 3b's stored one)
    .venv  python consistency_step3b_tm.py selftest                       (CPU: a planted case per outcome and control)
    .venv  python consistency_step3b_tm.py published                      (CPU: M1''s published R from its stored files)
    .venv  python consistency_step3b_tm.py read                           (CPU; refuses unless every gate passed)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[2], HERE.parents[1], HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import consistency_step3b as S3  # noqa: E402  (imported, never edited)

M1 = Path("/data/enric/reports/paper_c/consistency/step3b")     # M1''s stored read, floor and rows
OUT = Path(os.environ.get("CONSISTENCY_STEP3B_TM_OUT", "/data/enric/reports/paper_c/consistency/step3b_tm"))
GPU = "GTX TITAN X"
MODEL, IN_KEY = "terramind_v1_base_generate", "tok_sen1rtc@224"
K, BATCH, SEED = 4, 16, 20261222
ORDERS, ORD = S3.ORDERS, S3.ORD
MIN_TOKENS_EQUAL = 0.999
OFFSET_DN = 1000.0
PUBLISHED = {"A": -0.002, "B": 0.058}
UNITS = [f"{o}_{m}_{j}" for j in range(K) for o in ORDERS for m in ORDERS[o]]


def rows_of(smoke: bool) -> np.ndarray:
    doc = json.loads((M1 / "rows.json").read_text())
    if not doc["ok"]:
        raise SystemExit("3b's rows.json did not pass")
    return np.asarray(doc["smoke_rows" if smoke else "rows"], dtype=np.int64)


def require_rule() -> str:
    f, g = OUT / "rule.md", OUT / "rule.sha256"
    if not (f.exists() and g.exists()):
        raise SystemExit(f"refused: {f} and {g} do not both exist (the rule is not accepted yet)")
    h = S3.sha256(f)
    if g.read_text().split()[:1] != [h]:
        raise SystemExit(f"refused: {f} differs from its recorded hash")
    return h


def gate_ok(name: str) -> bool:
    f = OUT / f"{name}.json"
    return f.exists() and bool(json.loads(f.read_text()).get("ok"))


def seed_of(order: str, sample: int, b: int) -> int:
    return ((SEED * 10 + ORD[order]) * 10 + sample) * 1000 + b


def sampler_seed(order: str, sample: int, b: int) -> int:
    """The seed TerraMind's forward() draws from Python's random; output i then uses it + i."""
    return random.Random(seed_of(order, sample, b)).randint(-(2 ** 31), 2 ** 31 - 1)


def card() -> str:
    import torch
    if torch.cuda.device_count() != 1 or GPU not in torch.cuda.get_device_name(0):
        raise SystemExit(f"expected exactly one {GPU!r}")
    return torch.cuda.get_device_name(0)


# ====================================================================================== the +1000 DN offset, undone
def undo_s2(phys: np.ndarray) -> np.ndarray:
    """A decoded S2L2A in DN, moved by -1000 DN."""
    return phys - np.float32(OFFSET_DN)


def undo_ndvi(ndvi: np.ndarray, s2_true: np.ndarray) -> np.ndarray:
    """NDVI (..., H, W) x (B04 + B08 + 2000) / (B04 + B08) with the true bands (..., 12, H, W) in DN, negatives as 0,
    clipped to [-1, 1]; pixels where the bands sum to 0 keep their value."""
    from terramesh_tok import clean as CL
    s = sum(np.clip(s2_true[..., b, :, :].astype(np.float64), 0, None) for b in (CL._B04, CL._B08))
    on = s > 0
    return np.where(on, np.clip(ndvi * (s + 2 * OFFSET_DN) / np.where(on, s, 1.0), -1, 1), ndvi).astype(np.float32)


# ====================================================================================== TerraMind (mor)
def build(order: str, dev: str):
    """-> (model, first key, second key, captured tokens, captured input tokens). TerraMind's own decode is skipped."""
    import torch
    from terratorch.registry import FULL_MODEL_REGISTRY
    torch.set_float32_matmul_precision("highest")
    first, second = ORDERS[order]
    m = FULL_MODEL_REGISTRY.build(MODEL, modalities=[IN_KEY], output_modalities=[first, second], pretrained=True,
                                  standardize=False).to(dev).eval()
    keys = list(m.output_modalities)
    if len(keys) != 2 or [m.output_mod_name_mapping[k] for k in keys] != [first, second]:
        raise SystemExit(f"TerraMind's outputs {keys} are not {first} then {second}")
    if (m.temps, m.top_p, m.top_k, m.decoding_steps) != (1.0, 0.8, 0, 1):
        raise SystemExit("TerraMind's sampler is not at its released settings")
    cap, enc = {}, []
    for k in m.tokenizer.keys():
        def grab(tok, *a, _k=k, **kw):
            cap[_k] = tok.detach().cpu()
            return torch.zeros(tok.shape[0], 1, 1, 1)
        m.tokenizer[k].decode_tokens = grab
    in_key = m.mod_name_mapping[IN_KEY]
    orig = m.tokenizer[in_key].encode

    def keep(x, *a, **kw):
        r = orig(x, *a, **kw)
        enc.append((r if isinstance(r, torch.Tensor) else r[-1]).detach().cpu())
        return r
    m.tokenizer[in_key].encode = keep
    return m, keys[0], keys[1], cap, enc


def inputs(rows):
    import torch
    DE = S3.dec_module()
    from terramesh_tok import preprocess as P
    import tm_compare_eval as TM
    TM.check_stats()
    src = DE.D.read_rasters("S1RTC", rows, "clean")
    return torch.cat([P.prepare(a, "S1RTC", device="cpu")[0] for a in src]), DE.D.read_tokens("S1RTC", rows, "clean")


class Spy:
    """Counts what the encoder sees at each output and, on `probe`, compares output 2's logits under changed first
    outputs. Probes run with a fixed seed, and each generation step re-seeds itself, so they do not touch the samples."""

    def __init__(self, m, k1: str, k2: str, probe: bool = False):
        self.s, self.k1, self.k2, self.probe = m.sampler, k1, k2, probe
        self.visible, self.target, self.diff, self._on = [], [], {}, False
        enc, step = self.s.forward_mask_encoder_generation, self.s.roar_step_batched

        def enc2(d):
            r = enc(d)
            if self._on:
                v = (~r[2]).reshape(r[2].shape[0], -1).sum(1)
                self.visible.append(sorted(set(int(x) for x in v)))
            return r

        def step2(mod_dict, target_mod, num_select, *a, **kw):
            if self.probe and target_mod == self.k2:
                self.compare(mod_dict, num_select)
            self.target.append(target_mod)
            self._on = True
            r = step(mod_dict, target_mod, num_select, *a, **kw)
            self._on = False
            return r
        self.s.forward_mask_encoder_generation, self.s.roar_step_batched = enc2, step2

    def compare(self, d, n):
        import torch

        def logits(x):
            return self.s.forward_enc_dec_roar_batched(copy.deepcopy(x), self.k2, n, seed=1)[0].float()

        def per_row(a, b):
            return [float(x) for x in (a - b).abs().flatten(1).amax(1)]
        with torch.no_grad():
            base, swap, hid = logits(d), copy.deepcopy(d), copy.deepcopy(d)
            swap[self.k1]["tensor"] = swap[self.k1]["tensor"].roll(1, 0)
            hid[self.k1]["input_mask"] = torch.ones_like(hid[self.k1]["input_mask"])
            hid2 = copy.deepcopy(hid)
            hid2[self.k1]["tensor"] = hid2[self.k1]["tensor"].roll(1, 0)
            self.diff = {"same": per_row(base, logits(d)), "swapped": per_row(base, logits(swap)),
                         "swapped_while_hidden": per_row(logits(hid), logits(hid2))}


def cmd_gate(a) -> int:
    """Wiring only; no E, R or accuracy is computed here."""
    import torch
    dev, gpu = ("cpu", "cpu") if a.cpu else ("cuda:0", card())
    rows = rows_of(a.cpu)[:a.rows]
    x, ours = inputs(rows)
    res, checks = {}, {}
    for o in ORDERS:
        m, k1, k2, cap, enc = build(o, dev)
        spy = Spy(m, k1, k2, probe=True)
        random.seed(seed_of(o, 9, 0))                                 # sample 9: a seed the test never uses
        with torch.no_grad():
            m(x.to(dev))
        got = torch.cat(enc).numpy().reshape(ours.shape)
        res[o] = {"outputs": [k1, k2], "decoder_targets": spy.target, "visible": spy.visible,
                  "input_tokens_equal": float((got == ours).mean()),
                  "control_other_rows_tokens_equal": float((got == np.roll(ours, 1, 0)).mean()),
                  "max_abs_logit_diff": spy.diff, "codes_shape": [list(cap[k].shape) for k in (k1, k2)]}
        same = max(spy.diff["same"])
        checks[f"{o}: input tokens equal ours, another row's do not"] = (
            res[o]["input_tokens_equal"] >= MIN_TOKENS_EQUAL > res[o]["control_other_rows_tokens_equal"])
        checks[f"{o}: written in this order"] = spy.target == [k1, k2]
        checks[f"{o}: 196 then 392 visible"] = spy.visible == [[196], [392]]
        checks[f"{o}: swapping the first output changes output 2's logits"] = min(spy.diff["swapped"]) > max(1e-2, 100 * same)
        checks[f"{o}: control, swapping a hidden first output does not"] = (
            max(spy.diff["swapped_while_hidden"]) <= max(1e-3, 10 * same))
        del m, spy
    ok = all(checks.values())
    S3.dump(OUT / ("gate_cpu.json" if a.cpu else "gate.json"),
            {"ok": ok, "checks": checks, "numbers": res, "rows": rows.tolist(), "gpu": gpu, "made": S3.now(),
             "code_sha256": S3.sha256(Path(__file__))})
    for k_, v in checks.items():
        print("PASS" if v else "FAIL", k_)
    print(json.dumps(res), flush=True)
    return 0 if ok else 1


def cmd_generate(a) -> int:
    import torch
    rule, gpu = require_rule(), card()
    dst = OUT / ("smoke" if a.smoke else "") / "gen" / f"{a.order}_{a.sample}.npz"
    if dst.exists():
        print(f"{dst}: done already")
        return 0
    if not gate_ok("gate"):
        raise SystemExit("generation needs gate.json to have passed")
    rows = rows_of(a.smoke)
    t0 = time.time()
    x, ours = inputs(rows)
    m, k1, k2, cap, enc = build(a.order, "cuda:0")
    spy = Spy(m, k1, k2)
    codes = {1: [], 2: []}
    with torch.no_grad():
        for b, i in enumerate(range(0, len(rows), BATCH)):
            random.seed(seed_of(a.order, a.sample, b))
            cap.clear()
            m(x[i:i + BATCH].to("cuda:0"))
            for blk, k in ((1, k1), (2, k2)):
                codes[blk].append(cap[k].numpy().reshape(-1, 196).astype(np.uint16))
    eq = float((torch.cat(enc).numpy().reshape(ours.shape) == ours).mean())
    n_b = len(range(0, len(rows), BATCH))
    if eq < MIN_TOKENS_EQUAL or spy.visible != [[196], [392]] * n_b or spy.target != [k1, k2] * n_b:
        raise SystemExit(f"wiring: input tokens equal {eq:.5f}, visible {spy.visible[:2]}, targets {spy.target[:2]}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, rows=rows, codes1=np.concatenate(codes[1]), codes2=np.concatenate(codes[2]), order=a.order,
             sample=a.sample, batch=BATCH, input_tokens_equal=eq, gpu=gpu, rule_sha256=rule,
             code_sha256=S3.sha256(Path(__file__)))
    os.replace(tmp, dst)
    print(f"{S3.now()} generated {dst.name}: {len(rows)} rows, input tokens equal {eq:.5f}, {time.time() - t0:.0f} s", flush=True)
    return 0


def unit_of(unit: str):
    """-> (modality, smoke, None for the floor or (order, block, sample))."""
    smoke = unit.startswith("smoke_")
    u = unit[len("smoke_"):] if smoke else unit
    if u in ("floor_S2L2A", "floor_NDVI"):
        return u[len("floor_"):], smoke, None
    if u not in UNITS:
        raise SystemExit(f"unknown unit {unit}")
    o, mod, j = u.split("_")
    return mod, smoke, (o, 1 + ORDERS[o].index(mod), int(j))


def cmd_decode(a) -> int:
    """3b's decode (its cmd_decode) on TerraMind's codes, plus err_fixed."""
    import torch
    rule, gpu = require_rule(), card()
    mod, smoke, how = unit_of(a.unit)
    dst = OUT / ("smoke" if smoke else "") / "dec" / f"{a.unit}.npz"
    if dst.exists():
        print(f"{dst}: done already")
        return 0
    DE = S3.dec_module()
    from terramesh_tok import clean as CL, contract as C
    rows = rows_of(smoke)
    if how is None:
        grids = DE.D.read_tokens(mod, rows, "clean")
    else:
        z = np.load(OUT / ("smoke" if smoke else "") / "gen" / f"{how[0]}_{how[2]}.npz")
        if not np.array_equal(z["rows"], rows) or str(z["rule_sha256"]) != rule:
            raise SystemExit("the generation's rows or rule differ")
        grids = z[f"codes{how[1]}"]
    grids = np.asarray(grids, dtype=np.int64).reshape(len(rows), C.GRID, C.GRID)
    t0 = time.time()
    tok = DE.TK.build(mod, device=DE.TK.DEVICE)
    sched = DE.CT.scheduler_like(tok, **DE.CT.VARIANTS["noclip"])
    refs = [S3.crop(x).astype(np.float32) for x in DE.D.read_rasters(mod, rows, "clean")]
    out = DE.decode(tok, mod, grids, sched)                                     # (N, C, 224, 224), z units
    err, err_ml7, _ = DE.score(mod, out, refs)
    mean = np.array(C.V1_TOK_MEAN[mod], dtype=np.float32)[:, None, None]
    std = np.array(C.V1_TOK_STD[mod], dtype=np.float32)[:, None, None]
    phys = out.numpy() * std + mean
    mp = (CL.ndvi_from_s2(phys)[:, 0] if mod == "S2L2A" else phys[:, 0]).astype(np.float32)
    if mod == "S2L2A":
        fixed = undo_s2(phys)
    else:
        s2 = np.stack([S3.crop(x) for x in DE.D.read_rasters("S2L2A", rows, "clean")])
        fixed = undo_ndvi(phys[:, 0], s2)[:, None]
    err_fixed = DE.score(mod, torch.from_numpy(((fixed - mean) / std).astype(np.float32)), refs)[0]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, rows=rows, err=err, err_ml7=err_ml7, err_fixed=err_fixed, map=mp, unit=a.unit, modality=mod, gpu=gpu,
             rule_sha256=rule, seconds_total=time.time() - t0, code_sha256=S3.sha256(Path(__file__)))
    os.replace(tmp, dst)
    print(f"{S3.now()} decoded {a.unit}: {len(rows)} images, {time.time() - t0:.0f} s", flush=True)
    return 0


def cmd_floor_gate(a) -> int:
    """Our floor decodes against 3b's stored ones. Control: 3b's errors one row along."""
    checks, res = {}, {}
    for mod in ("S2L2A", "NDVI"):
        o, s = np.load(OUT / "dec" / f"floor_{mod}.npz"), np.load(M1 / "dec" / f"floor_{mod}.npz")
        if not np.array_equal(o["rows"], s["rows"]):
            raise SystemExit(f"{mod}: rows differ")
        rel = np.abs(o["err"] - s["err"]) / s["err"]
        ctl = np.abs(o["err"] - np.roll(s["err"], 1)) / np.roll(s["err"], 1)
        res[mod] = {"max_rel_err": float(rel.max()), "control_median_rel": float(np.median(ctl)),
                    "max_row_map_diff": float(np.abs(o["map"] - s["map"]).mean((1, 2)).max())}
        checks[mod] = bool(rel.max() <= S3.TOL_FLOOR < np.median(ctl) and res[mod]["max_row_map_diff"] <= S3.TOL_FLOOR)
    ok = all(checks.values())
    S3.dump(OUT / "floor_gate.json", {"ok": ok, "checks": checks, "numbers": res, "made": S3.now()})
    print(json.dumps(res, indent=1), "\nfloor gate:", "pass" if ok else "FAIL", flush=True)
    return 0 if ok else 1


# ====================================================================================== the read (.venv, CPU)
def row_mean(x: np.ndarray) -> np.ndarray:
    return x.mean(1) if x.ndim == 2 else x


def r_reps(E: dict, num: str, ix: np.ndarray) -> np.ndarray:
    f, i, c = (row_mean(E[k])[ix].mean(-1) for k in ("floor", "indep", num))
    return (c - f) / (i - f)


def decide(Et: dict, Em: dict, et: dict, em: dict, boot: int = S3.BOOT) -> dict:
    """The rule. Et, Em: E per row (TerraMind's, M1''s). et, em: err per row and sample of the first-written outputs
    ("S2L2A": order A's, "NDVI": order B's); et also holds "<output>|fixed"."""
    n = len(Et["floor"])
    idx, al = S3.boot_idx(n, boot), np.arange(n)
    scale = {"chance_minus_indep": S3.diff_stat(row_mean(Et["chance"]), row_mean(Et["indep"]), idx),
             "indep_minus_floor": S3.diff_stat(row_mean(Et["indep"]), Et["floor"], idx)}
    orders = {}
    for o in ORDERS:
        c = f"chain_{o}"
        dR = float(r_reps(Et, c, al) - r_reps(Em, c, al))
        cross, R = S3.ratio_stat(Et, f"cross_{o}", idx), S3.ratio_stat(Et, c, idx)
        orders[o] = {"R_terramind": R, "R_m1": S3.ratio_stat(Em, c, idx), "cross": cross,
                     "dE": S3.diff_stat(row_mean(Et[c]), row_mean(Em[c]), idx),
                     "dR": {"d": dR, "ci": S3.interval(dR, r_reps(Et, c, idx) - r_reps(Em, c, idx))},
                     "terramind_meets_bar1": S3.meets_first_bar(R), "cross_meets_bar1": S3.meets_first_bar(cross)}
    acc = {}
    for q in ("S2L2A", "NDVI"):
        acc[q] = S3.mse_ratio(em[q], et[q], idx)
        acc[f"{q}, offset undone where lower"] = S3.mse_ratio(em[q], np.minimum(et[q], et[f"{q}|fixed"]), idx)
    less_accurate = [k for k, s in acc.items() if s["ci"][0] > 1]
    d = [orders[o][q]["ci"] for o in ORDERS for q in ("dE", "dR")]
    bad = [k for k, s in scale.items() if not s["ci"][0] > 0]
    bad += [f"order {o}: cross-sample pairs meet the bar" for o in ORDERS if orders[o]["cross_meets_bar1"]]
    if bad:
        out, word = 0, "NO READING: " + "; ".join(bad)
    elif all(c[0] > 0 for c in d):
        if less_accurate:
            out, word = 2, "MORE CONSISTENT, LESS ACCURATE: no advantage is claimed (" + "; ".join(less_accurate) + ")"
        else:
            out, word = 1, "ADVANTAGE, PROVISIONAL: only if it also holds against TerraMind at its strongest"
    elif all(c[1] < 0 for c in d):
        out, word = 3, "TERRAMIND IS THE MORE CONSISTENT"
    elif all(orders[o]["terramind_meets_bar1"] for o in ORDERS):
        out, word = 4, "BOTH KEEP THEIR OUTPUTS CONSISTENT: not specific to our decoder"
    else:
        out, word = 5, "UNDECIDED: no claim either way"
    return {"outcome": out, "verdict": word, "less_accurate": less_accurate, "orders": orders, "scale": scale,
            "m1_err_over_terramind_err": acc}


def m1_E() -> dict:
    z = np.load(M1 / "read_E.npz")
    return {k: z[k] for k in z.files}


def published() -> dict:
    """M1''s R from read_E.npz, and E recomputed from its stored maps, against read.json and the published figures."""
    old, E = json.loads((M1 / "read.json").read_text()), m1_E()
    idx = S3.boot_idx(len(E["floor"]))

    def mp(u):
        return np.load(M1 / "dec" / f"{u}.npz")["map"]
    fl_f, fl_n, res = mp("floor_S2L2A"), mp("floor_NDVI"), {}
    dev_E = float(np.abs(S3.e_map(fl_n, fl_f) - E["floor"]).max())
    for j in range(S3.K):                                             # a sample at a time: the maps are large
        m = {f"{o}_{q}": mp(f"{o}_{q}_{j}") for o in ORDERS for q in ORDERS[o]}
        for k, x, y in (("chain_A", "A_NDVI", "A_S2L2A"), ("chain_B", "B_NDVI", "B_S2L2A"), ("indep", "B_NDVI", "A_S2L2A")):
            dev_E = max(dev_E, float(np.abs(S3.e_map(m[x], m[y]) - E[k][:, j]).max()))
    for o in ORDERS:
        x, s = S3.ratio_stat(E, f"chain_{o}", idx), old["orders"][o]["R"]
        dev = max(abs(p - q) for p, q in zip([x["R"], *x["ci"]], [s["R"], *s["ci"]]))
        ctl = S3.ratio_stat(E, f"cross_{o}", idx)["R"]
        res[o] = {"R": x["R"], "ci": x["ci"], "max_deviation": dev, "control_cross_R": ctl,
                  "ok": bool(dev <= 1e-9 and round(x["R"], 3) == PUBLISHED[o] and abs(ctl - PUBLISHED[o]) > 0.1)}
    return {"ok": all(v["ok"] for v in res.values()) and dev_E <= 1e-9, "E_from_maps_max_deviation": dev_E,
            "orders": res, "made": S3.now()}


def cmd_published(a) -> int:
    r = published()
    S3.dump(OUT / "published.json", r)
    print(json.dumps(r, indent=1), flush=True)
    return 0 if r["ok"] else 1


def cmd_read(a) -> int:
    rule, code = require_rule(), S3.sha256(Path(__file__))
    r = published()
    S3.dump(OUT / "published.json", r)
    st = json.loads((OUT / "selftest.json").read_text()) if (OUT / "selftest.json").exists() else {}
    miss = [g for g in ("gate", "floor_gate", "selftest", "published") if not gate_ok(g)]
    if miss or st.get("code_sha256") != code:
        raise SystemExit(f"refusing to read: gates not passed: {miss}, or the selftest ran on another version")
    rows = rows_of(False)

    def get(d, u):
        z = np.load(d / "dec" / f"{u}.npz")
        if not np.array_equal(z["rows"], rows) or GPU not in str(z["gpu"]):
            raise SystemExit(f"{d}/{u}: other rows or another card")
        if d == OUT and (str(z["rule_sha256"]) != rule or str(z["code_sha256"]) != code):
            raise SystemExit(f"{u}: made under another rule or version of this file")
        return z
    fl = {m: get(M1, f"floor_{m}")["map"] for m in ("S2L2A", "NDVI")}
    zs = {f"{o}_{m}": [get(OUT, f"{o}_{m}_{j}") for j in range(K)] for o in ORDERS for m in ORDERS[o]}
    maps, errs, fixed = ({k: np.stack([z[q] for z in v], 1) for k, v in zs.items()} for q in ("map", "err", "err_fixed"))
    Et = S3.measure(fl["S2L2A"], fl["NDVI"], maps["A_S2L2A"], maps["A_NDVI"], maps["B_NDVI"], maps["B_S2L2A"],
                    S3.derange(len(rows)))
    et = {"S2L2A": errs["A_S2L2A"], "NDVI": errs["B_NDVI"], "S2L2A|fixed": fixed["A_S2L2A"], "NDVI|fixed": fixed["B_NDVI"]}
    em = {f"{o}_{m}": np.stack([get(M1, f"{o}_{m}_{j}")["err"] for j in range(S3.K)], 1) for o in ORDERS for m in ORDERS[o]}
    v = decide(Et, m1_E(), et, {"S2L2A": em["A_S2L2A"], "NDVI": em["B_NDVI"]})
    full = S3.verdict(Et, errs)
    full["verdict"] = full["verdict"].replace("M1'", "TerraMind")
    v.update({"terramind_under_3b": full, "published_m1": r,
              "err_means": {"terramind": {k: float(x.mean()) for k, x in errs.items()},
                            "m1": {k: float(x.mean()) for k, x in em.items()}},
              "share_of_samples_lower_with_offset_undone": {k: float((fixed[k] < errs[k]).mean()) for k in errs},
              "rule_sha256": rule, "code_sha256": code, "made": S3.now()})
    np.savez(OUT / "read_E.npz", **Et)
    S3.dump(OUT / "read.json", v)

    def f3(s, k):
        return f"{s[k]:.3f} [{s['ci'][0]:.3f}, {s['ci'][1]:.3f}]"
    L = [f"Step 3b on TerraMind-B ({v['made']}): outcome {v['outcome']}, {v['verdict']}"]
    for o, x in v["orders"].items():
        L.append(f"order {o}: R TerraMind {f3(x['R_terramind'], 'R')}, M1' {f3(x['R_m1'], 'R')}; dR {f3(x['dR'], 'd')}; "
                 f"dE {f3(x['dE'], 'd')}; cross R {f3(x['cross'], 'R')}")
    L += [f"M1' err / TerraMind err, {k}: {f3(s, 'ratio')}" for k, s in v["m1_err_over_terramind_err"].items()]
    L += [f"scale, {k}: {f3(s, 'd')}" for k, s in v["scale"].items()]
    L += [f"TerraMind under 3b's rule: {full['verdict']}", "err means: " + json.dumps(v["err_means"])]
    (OUT / "read.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)
    return 0


def offset_checks() -> dict:
    """The two corrections on a made-up true scene: an offset copy comes back, a clean sample is left as it is."""
    from terramesh_tok import clean as CL, contract as C
    r = np.random.default_rng(5)
    s2 = r.integers(50, 6000, (3, 12, 32, 32)).astype(np.float32)
    s2[:, CL._B04, 0, :8] = -20                                        # a negative band, read as 0
    s2[:, [CL._B04, CL._B08], 1, :8] = 0                               # pixels whose bands sum to 0
    std = {m: np.array(C.V1_TOK_STD[m], dtype=np.float64)[:, None, None] for m in ("S2L2A", "NDVI")}

    def err(m, x, t):
        return (((x.astype(np.float64) - t) / std[m]) ** 2).mean((1, 2, 3))
    # The offset is added to the bands the formula sees: a negative band counts as 0 before it.
    nonneg = np.clip(s2, 0, None)
    nd = CL.ndvi_from_s2(s2)[:, 0].astype(np.float64)[:, None]
    nd_off = CL.ndvi_from_s2(nonneg + OFFSET_DN)[:, 0].astype(np.float32)
    keep = np.ones((32, 32), bool)
    keep[1, :8] = False                                                # zero-sum pixels cannot be undone, by the rule
    fx = undo_ndvi(nd_off, s2)
    out = {"S2L2A": {"offset_as_written": err("S2L2A", s2 + OFFSET_DN, s2), "offset_undone": err("S2L2A", undo_s2(s2 + OFFSET_DN), s2)},
           "NDVI": {"offset_as_written": err("NDVI", nd_off[:, None], nd),
                    "offset_undone": (((fx - nd[:, 0])[:, keep] / std["NDVI"].item()) ** 2).mean(1)}}
    noisy = {"S2L2A": s2 + r.normal(0, 60, s2.shape), "NDVI": np.clip(nd + r.normal(0, 0.02, nd.shape), -1, 1)}
    for m, t in (("S2L2A", s2), ("NDVI", nd)):
        raw = err(m, noisy[m], t)
        fix = err(m, undo_s2(noisy[m]) if m == "S2L2A" else undo_ndvi(noisy[m][:, 0], s2)[:, None], t)
        out[m].update({"clean_as_written": raw, "clean_kept": np.minimum(raw, fix)})
    ok = {f"{m}: an offset copy comes back to err about 0": bool((v["offset_undone"] < 1e-4).all() and (v["offset_as_written"] > 1e-2).all())
          for m, v in out.items()}
    ok.update({f"{m}: a clean sample is left as it is": bool((v["clean_kept"] == v["clean_as_written"]).all()) for m, v in out.items()})
    ok["NDVI: zero-sum pixels keep their value"] = bool((fx[:, 1, :8] == nd_off[:, 1, :8]).all())
    ok["NDVI: stays within [-1, 1]"] = bool(np.abs(undo_ndvi(np.full((3, 32, 32), 0.9, np.float32), s2)).max() <= 1)
    return {"checks": ok, "numbers": {m: {k: float(x.max()) for k, x in v.items()} for m, v in out.items()}}


def cmd_selftest(a) -> int:
    """A planted case per outcome and per control, the offset corrections, and the seeds."""
    n = 256

    def E(k, chain_a, chain_b, cross=0.2, chance=0.39, indep=0.2, seed=0, sd=0.01):
        r = np.random.default_rng([7, seed])

        def e(m, s=sd):
            return m + s * r.standard_normal((n, k))
        fl = 0.1 + 0.02 * np.random.default_rng(3).standard_normal(n)         # one floor, shared by both models
        return {"floor": fl, "indep": e(indep, 0.01), "chance": e(chance, 0.01), "chain_A": e(chain_a), "chain_B": e(chain_b),
                "cross_A": e(cross, 0.01), "cross_B": e(cross, 0.01)}

    def errs(s2=1.0, nd=0.6, s2f=2.0, ndf=2.0, k=K, seed=0):
        r = np.random.default_rng([8, seed])
        return {q: v + 0.02 * r.standard_normal((n, k))
                for q, v in (("S2L2A", s2), ("NDVI", nd), ("S2L2A|fixed", s2f), ("NDVI|fixed", ndf))}
    ours, eo_ = E(8, 0.105, 0.105, seed=1), errs(s2=0.98, nd=0.59, k=8, seed=1)
    worse = E(4, 0.14, 0.14)
    sF, nF = "S2L2A, offset undone where lower", "NDVI, offset undone where lower"
    # name -> (E, err, outcome, the accuracy readings that must fire; None: not checked)
    cases = {
        "1 TerraMind less consistent in both orders, no more accurate": (worse, errs(), 1, []),
        "2 the same, TerraMind's S2L2A more accurate": (worse, errs(s2=0.8), 2, ["S2L2A", sF]),
        "2 the same, TerraMind's NDVI more accurate": (worse, errs(nd=0.5), 2, ["NDVI", nF]),
        "2 the same, only with S2L2A's offset undone": (worse, errs(s2=1.4, s2f=0.8), 2, [sF]),
        "2 the same, only with NDVI's offset undone": (worse, errs(nd=0.9, ndf=0.45), 2, [nF]),
        "3 TerraMind more consistent in both orders": (E(4, 0.09, 0.09), errs(), 3, None),
        "4 level, TerraMind meets the bar": (E(4, 0.105, 0.105, seed=2), errs(), 4, None),
        "4 one order worse, TerraMind still meets the bar": (E(4, 0.14, 0.105, seed=2), errs(), 4, None),
        "5 one order level, the other above the bar": (E(4, 0.18, 0.105, seed=2), errs(), 5, None),
        "5 noisy, neither resolved nor meeting the bar": (E(4, 0.16, 0.16, sd=1.5), errs(), 5, None),
        "control: cross-sample pairs meet the bar": (E(4, 0.14, 0.14, cross=0.12), errs(), 0, None),
        "control: chance not above separate": (E(4, 0.14, 0.14, chance=0.2), errs(), 0, None),
        "control: separate not above the floor": (E(4, 0.14, 0.14, indep=0.1), errs(), 0, None)}
    checks, got = {}, {}
    for name, (Et, et, want, fire) in cases.items():
        v = decide(Et, ours, et, eo_, boot=400)
        checks[name] = v["outcome"] == want and (fire is None or v["less_accurate"] == fire)
        got[name] = {"outcome": v["outcome"], "want": want, "verdict": v["verdict"], "fired": v["less_accurate"]}
    v = decide(worse, ours, errs(), eo_, boot=400)
    checks["planted dE 0.035 and dR 0.35 recovered"] = (abs(v["orders"]["A"]["dE"]["d"] - 0.035) < 0.002
                                                        and abs(v["orders"]["A"]["dR"]["d"] - 0.35) < 0.03)
    used = [sampler_seed(o, j, b) + i for o in ORDERS for j in range(K) for b in range(n // BATCH) for i in (0, 1)]
    checks[f"{len(used)} sampler seeds, all distinct"] = len(set(used)) == len(used)
    off = offset_checks()
    checks.update(off["checks"])
    ok = all(checks.values())
    for k_, g in checks.items():
        print("PASS" if g else "FAIL", k_, "" if g or k_ not in got else got[k_])
    print("offset, max err:", json.dumps(off["numbers"]), flush=True)
    S3.dump(OUT / "selftest.json", {"ok": ok, "checks": checks, "cases": got, "offset": off["numbers"], "made": S3.now(),
                                    "code_sha256": S3.sha256(Path(__file__))})
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("floor-gate", "selftest", "published", "read"):
        sub.add_parser(name)
    g = sub.add_parser("gate")
    g.add_argument("--cpu", action="store_true")
    g.add_argument("--rows", type=int, default=16)
    s = sub.add_parser("generate")
    s.add_argument("--order", choices=list(ORDERS), required=True)
    s.add_argument("--sample", type=int, choices=range(K), required=True)
    s.add_argument("--smoke", action="store_true")
    sub.add_parser("decode").add_argument("--unit", required=True)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    return {"gate": cmd_gate, "generate": cmd_generate, "decode": cmd_decode, "floor-gate": cmd_floor_gate,
            "selftest": cmd_selftest, "published": cmd_published, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
