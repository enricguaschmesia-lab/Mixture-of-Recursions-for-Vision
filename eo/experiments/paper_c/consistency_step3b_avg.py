#!/usr/bin/env python
"""Paper C, beside Step 3b on TerraMind-B at its strongest: accuracy when each model answers with the average of 8 samples.

It decides nothing in that test (consistency_step3b_tm2.py, whose decoded NDVI and S2L2A images it reads after its run). The rule is
OUT/rule.md; `images` and `read` refuse without it and its rule.sha256. For K independent samples the average's expected err is
A + V / K, with V the unbiased variance over the samples held and A = one sample's err minus V.

    mor  python consistency_step3b_avg.py images --sample J   (GTX Titan X: M1''s first-written S2L2A, decoded again and kept)
    mor  python consistency_step3b_avg.py read                                  (CPU)
    mor  python consistency_step3b_avg.py dry                                   (CPU: the first test's NDVI, already read on 22 Dec)
    mor  python consistency_step3b_avg.py selftest                              (CPU)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[2], HERE.parents[1], HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import consistency_step3b as S3  # noqa: E402  (imported, never edited)
import consistency_step3b_tm as T1  # noqa: E402  (imported, never edited)

OUT = Path(os.environ.get("CONSISTENCY_STEP3B_AVG_OUT", "/data/enric/reports/paper_c/consistency/step3b_avg"))
TM2 = Path("/data/enric/reports/paper_c/consistency/step3b_tm2")
FIRST = Path("/data/enric/reports/paper_c/consistency/step3b_tm")
KS, HELD, TOL = (1, 2, 4, 8), 4, 1e-3
UNIT = {"S2L2A": "A_S2L2A", "NDVI": "B_NDVI"}                               # each output where it is written first


def require_rule() -> str:
    f, g = OUT / "rule.md", OUT / "rule.sha256"
    if not (f.exists() and g.exists()):
        raise SystemExit(f"refused: {f} and {g} do not both exist (the rule is not accepted yet)")
    h = S3.sha256(f)
    if g.read_text().split()[:1] != [h]:
        raise SystemExit(f"refused: {f} differs from its recorded hash")
    return h


def me() -> str:
    return S3.sha256(Path(__file__))


def folder(model: str) -> Path:
    """Where a model's decoded units are."""
    return {"m1": T1.M1, "released": FIRST}.get(model, TM2 / model)


def image(model: str, j: int) -> Path:
    """M1''s S2L2A images are decoded again here; the stronger test keeps TerraMind's."""
    return OUT / "img" / f"m1_{j}.npy" if model == "m1" else TM2 / model / "img" / f"A_S2L2A_{j}.npy"


def z_stats(mod: str) -> tuple:
    from terramesh_tok import contract as C
    return tuple(np.array(v[mod], dtype=np.float32)[:, None, None] for v in (C.V1_TOK_MEAN, C.V1_TOK_STD))


def rasters(mod: str, rows) -> np.ndarray:
    return np.stack([S3.crop(x).astype(np.float32) for x in S3.dec_module().D.read_rasters(mod, rows, "clean")])


def cmd_images(a) -> int:
    """3b's decode of one of M1''s samples of first-written S2L2A, keeping the 12-band image (z units, float16)."""
    rule, gpu = require_rule(), T1.card()
    dst = image("m1", a.sample)
    if dst.exists():
        print(f"{dst}: done already")
        return 0
    from terramesh_tok import contract as C
    rows = T1.rows_of(False)
    grids = S3.gen_codes("A", 1, a.sample)
    DE, t0 = S3.dec_module(), time.time()
    tok = DE.TK.build("S2L2A", device=DE.TK.DEVICE)
    out = DE.decode(tok, "S2L2A", np.asarray(grids).reshape(len(rows), C.GRID, C.GRID), DE.CT.scheduler_like(tok, **DE.CT.VARIANTS["noclip"])).numpy()
    m, s = z_stats("S2L2A")
    err = row_err(out, (rasters("S2L2A", rows) - m) / s)
    old = np.load(folder("m1") / "dec" / f"A_S2L2A_{a.sample}.npz")["err"]
    if np.abs(err - old).max() > TOL * old.max():
        raise SystemExit(f"this decode's err differs from the stored one by up to {np.abs(err - old).max():.3g}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst.with_suffix(".tmp.npy"), out.astype(np.float16))
    os.replace(dst.with_suffix(".tmp.npy"), dst)
    S3.dump(dst.with_suffix(".json"), {"gpu": gpu, "rule_sha256": rule, "code_sha256": me(), "max_err_difference": float(np.abs(err - old).max()),
                                       "seconds": time.time() - t0, "made": S3.now()})
    print(f"{S3.now()} M1' sample {a.sample}: {time.time() - t0:.0f} s", flush=True)
    return 0


# ====================================================================================== the measure
def row_err(x, ref) -> np.ndarray:
    return np.array([np.nanmean((np.asarray(p, np.float64) - r) ** 2) for p, r in zip(x, ref)])


def gradient(x) -> float:
    return float(np.nanmean(np.abs(np.diff(x, axis=-1))) + np.nanmean(np.abs(np.diff(x, axis=-2))))


def split(samples: list, ref) -> dict:
    """samples: arrays (N, C, H, W), ref the same. -> per row A and V, each sample's err, and the gradients at K = 1, K = HELD and of the truth."""
    n, k = len(ref), len(samples)
    A, V, each, g = np.zeros(n), np.zeros(n), np.zeros((n, k)), np.zeros((n, 3))
    for i in range(n):
        x = np.stack([np.asarray(s[i], np.float64) for s in samples])
        d = x - ref[i]
        each[i] = np.nanmean(d ** 2, axis=(1, 2, 3))
        V[i] = np.nanmean(np.where(np.isnan(ref[i]), np.nan, x.var(0, ddof=1)))
        A[i] = each[i].mean() - V[i]
        g[i] = np.mean([gradient(q) for q in x]), gradient(x[:HELD].mean(0)), gradient(ref[i])
    return {"A": A, "V": V, "each": each, "grad": g}


def at(s: dict, k: int) -> np.ndarray:
    return s["A"] + s["V"] / k


def ratios(ours: dict, theirs: dict, idx) -> dict:
    out = {}
    for k in KS:
        r = S3.mse_ratio(at(ours, k)[:, None], at(theirs, k)[:, None], idx)
        out[k] = {"m1": float(at(ours, k).mean()), "terramind": float(at(theirs, k).mean()), "ratio": r["ratio"], "ci": r["ci"], "reading": word(r["ci"])}
    return out


def word(ci) -> str:
    return "M1' more accurate" if ci[1] < 1 else "TerraMind more accurate" if ci[0] > 1 else "no difference shown"


def load(model: str, mod: str, rows, m, s) -> tuple:
    """-> (samples in z units, their stored err, the stored err with the offset undone or None)"""
    n = S3.K if (model, mod) == ("m1", "NDVI") else HELD
    zs = [np.load(folder(model) / "dec" / f"{UNIT[mod]}_{j}.npz") for j in range(n)]
    if any(not np.array_equal(z["rows"], rows) for z in zs):
        raise SystemExit(f"{model} {mod}: other rows")
    x = [(z["map"][:, None] - m) / s for z in zs] if mod == "NDVI" else [np.load(image(model, j), mmap_mode="r") for j in range(n)]
    return x, np.stack([z["err"] for z in zs], 1), np.stack([z["err_fixed"] for z in zs], 1) if "err_fixed" in zs[0].files else None


def undone(x: list, err, fixed, mod: str, s2, m, s) -> list:
    """Every sample whose err the undone offset lowers, with it undone (the test's own correction)."""
    out = []
    for j, q in enumerate(x):
        q = np.array(q, dtype=np.float32)
        on = fixed[:, j] < err[:, j]
        p = q[on] * s + m
        if on.any():
            q[on] = ((T1.undo_s2(p) if mod == "S2L2A" else T1.undo_ndvi(p[:, 0], s2[on])[:, None]) - m) / s
        out.append(q)
    return out


def analyse(models: list, mods: list, idx) -> tuple:
    rows, res, bad = T1.rows_of(False), {}, []
    s2 = rasters("S2L2A", rows)
    for mod in mods:
        m, s = z_stats(mod)
        ref = ((s2 if mod == "S2L2A" else rasters("NDVI", rows)) - m) / s

        def checked(name, x, err):
            got = split(x, ref)
            if np.abs(got["each"] / err - 1).max() > TOL:
                bad.append(f"{name} {mod}: err recomputed differs by up to {np.abs(got['each'] / err - 1).max():.2g}")
            if np.median(np.abs(row_err(x[0], np.roll(ref, 1, 0)) / err[:, 0] - 1)) < 0.05:
                bad.append(f"{name} {mod}: another row's raster gives the same err")
            return got
        x, err, _ = load("m1", mod, rows, m, s)
        ours = checked("m1", x, err)
        for t in models:
            x, err, fixed = load(t, mod, rows, m, s)
            as_is = checked(t, x, err)
            fix = checked(f"{t}, offset undone", undone(x, err, fixed, mod, s2, m, s), np.minimum(err, fixed))
            g = {n: {f"K={k}": float(q["grad"][:, i].mean() / q["grad"][:, 2].mean()) for i, k in enumerate((1, HELD))} for n, q in (("m1", ours), ("terramind", as_is))}
            res[f"{mod} {t}"] = {"as written": ratios(ours, as_is, idx), "offset undone": ratios(ours, fix, idx), "gradient_over_truth": g,
                                 "samples": {"m1": ours["each"].shape[1], "terramind": as_is["each"].shape[1]}}
    return res, bad


def report(res: dict, bad: list, title: str) -> list:
    L = [f"{title} ({S3.now()})" + (": NO READING: " + "; ".join(bad) if bad else ": decides nothing in the stronger test's verdict")]
    for name, v in res.items():
        L.append(f"== {name} (samples held: M1' {v['samples']['m1']}, TerraMind {v['samples']['terramind']})")
        for how in ("as written", "offset undone"):
            L += [f"  {how}, average of {k}: M1' {x['m1']:.4f}, TerraMind {x['terramind']:.4f}, ratio {x['ratio']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]"
                  f" -> {x['reading']}" for k, x in v[how].items()]
        L.append("  gradient over the truth's: " + "; ".join(f"{n} " + ", ".join(f"{k} {q:.2f}" for k, q in g.items()) for n, g in v["gradient_over_truth"].items()))
    return L


def cmd_read(a) -> int:
    dry = a.cmd == "dry"
    rule = None if dry else require_rule()
    if not dry:
        st = json.loads((OUT / "selftest.json").read_text()) if (OUT / "selftest.json").exists() else {}
        if not st.get("ok") or st.get("code_sha256") != me():
            raise SystemExit("the selftest did not pass on this version")
        t2 = json.loads((TM2 / "read.json").read_text()) if (TM2 / "read.json").exists() else {}
        if not t2.get("outcome"):
            raise SystemExit("the stronger test has no reading yet")
    res, bad = analyse(["released"] if dry else ["p08", "t1"], ["NDVI"] if dry else ["NDVI", "S2L2A"], S3.boot_idx(len(T1.rows_of(False))))
    L = report(res, bad, "DRY RUN on the first test's NDVI" if dry else "Accuracy for averaged samples")
    S3.dump(OUT / ("dry.json" if dry else "read.json"), {"ok": not bad, "failed": bad, "results": res, "rule_sha256": rule, "code_sha256": me(), "made": S3.now()})
    (OUT / ("dry.txt" if dry else "read.txt")).write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 1 if bad else 0


def cmd_selftest(a) -> int:
    r, n = np.random.default_rng(0), 64
    ref = r.standard_normal((n, 2, 24, 24))
    ref[0, :, :3] = np.nan                                                     # a row with missing pixels

    def model(bias, sd, k):
        off = bias * np.exp(0.2 * r.standard_normal((n, 1, 1, 1)))
        return [np.nan_to_num(ref) + off + sd * r.standard_normal(ref.shape) for _ in range(k)]
    wide, narrow, idx = split(model(0.5, 0.8, 8), ref), split(model(0.65, 0.2, 4), ref), S3.boot_idx(n)
    x = model(0.4, 0.5, 4)
    s = split(x, ref)
    direct = row_err(np.mean(x, 0), ref)
    q = ratios(wide, narrow, idx)
    checks = {"planted spread recovered": abs(wide["V"].mean() - 0.64) < 0.01 and abs(narrow["V"].mean() - 0.04) < 0.001,
              "the formula at K = 4 is the direct average of 4": np.abs(at(s, 4) - direct).max() < 1e-12,
              "control: at K = 2 it is not": np.abs(at(s, 2) - direct).min() > 1e-3,
              "a wide, better-centred model loses at 1 sample": q[1]["reading"] == "TerraMind more accurate",
              "and wins at 8": q[8]["reading"] == "M1' more accurate",
              "two equal models show no difference": word(ratios(split(model(0.5, 0.5, 4), ref), split(model(0.5, 0.5, 4), ref), idx)[8]["ci"]) == "no difference shown",
              "averaging lowers the gradient of noisy samples": wide["grad"][:, 1].mean() < 0.9 * wide["grad"][:, 0].mean()}
    s2 = np.full((n, 12, 24, 24), 1500.0, np.float32)
    s2[:, 7] = 3000.0
    m, sd = np.float32(0.3), np.float32(0.2)
    nd = (np.full((n, 1, 24, 24), 1500 / 6500, np.float32) - m) / sd           # the pair 1500, 3000 read with +1000 on each band
    e, f = np.ones((n, 1)), np.where(np.arange(n) < n // 2, 0.5, 2.0)[:, None]
    z = undone([nd], e, f, "NDVI", s2, m, sd)[0] * sd + m
    checks["an offset NDVI sample comes back, and only where that lowers err"] = np.allclose(z[: n // 2], 1500 / 4500, atol=1e-5) and np.allclose(z[n // 2:], 1500 / 6500, atol=1e-5)
    ok = bool(all(checks.values()))
    for k, v in checks.items():
        print("PASS" if v else "FAIL", k)
    S3.dump(OUT / "selftest.json", {"ok": ok, "checks": {k: bool(v) for k, v in checks.items()}, "made": S3.now(), "code_sha256": me()})
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for n in ("read", "dry", "selftest"):
        sub.add_parser(n)
    i = sub.add_parser("images")
    i.add_argument("--sample", type=int, choices=range(HELD), required=True)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    return {"images": cmd_images, "read": cmd_read, "dry": cmd_read, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
