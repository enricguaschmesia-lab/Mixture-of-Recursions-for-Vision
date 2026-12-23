#!/usr/bin/env python
"""Meeting point 5, the old tasks: what a second pass is worth on TerraMesh images (E1) and PASTIS maps in R-mm5b, beside
R-mx (docs, notes/routing/mor_mm5b_point5_2026-12-22.md, section 5 item 4: the rule, written before any number).

    capture  --model M42|M43|R42|R43 --set e1|pastis [--ckpt 3300|990] [--smoke N]      (.venv, one GPU)
             router_info.py's forced-depth capture, as DC ran it for R-mx (mor-warmup's f298da9 copy, checked by its
             hash, in the frozen tree tree_mxg): the same configs, rows, gate draws and fp16. M42 and M43 are R-mm5b's
             seeds, loaded with R42's and R43's configs, so only the checkpoint changes (same vocabulary and shape).
             The large feature arrays are not saved: only the losses and the layout are read.
    read     (CPU) the tables, the card check and the paired difference to R-mx.
    selftest (CPU) planted cases for the read.

Outputs: $ROUTER_INFO_OUT/<model>_<set>[_ck990][_smokeN]/{capture.json,ce.npz,meta_arrays.npz}.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

PH3 = Path("/data/enric/runs/pretrain/phase3")
RINFO = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/mor-warmup/hxnp/router_info_f298da9.py")
RINFO_SHA = "9573366389ea"
MM5B = {"M42": (PH3 / "mxrmm5b_s42_20261222_2321", "eo_mor_mx/r_mx", "rand"),
        "M43": (PH3 / "mxrmm5b_s43_20261223_0246", "eo_mor_mx/r_mx_s43", "rand")}
BIG = ("x0.npy", "h1.npy", "lm_head.npy")

OUT = Path("/data/enric/reports/paper_c/mor_mm5b/oldtasks")
RI3300 = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/router-info")          # R42 and R43 at 3300
DC990 = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/mor-warmup/hxnp/dc")     # ... and at 990 (DC)
DC_TABLE = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/mor-warmup/hxnp/dc_read/dc.json")
KINDS = {1: "S2L2A", 2: "S1GRD", 3: "S1RTC", 4: "DEM", 5: "NDVI", 6: "LULC", 10: "PASTIS"}
NOT_READ = ("S1GRD",)                                 # 2,156 tokens: shown, not read
N_BOOT = 2000
CARD_GAIN, CARD_CE = 0.001, 0.05                      # nats: the card check's two limits
SMOKE = {"e1": 40, "pastis": 5}


def cmd_capture(a) -> int:
    got = hashlib.sha256(RINFO.read_bytes()).hexdigest()
    if not got.startswith(RINFO_SHA):
        raise SystemExit(f"{RINFO} is not f298da9's router_info.py ({got[:12]})")
    spec = importlib.util.spec_from_file_location("router_info_f298da9", RINFO)
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    R.MODELS.update(MM5B)
    save = np.save

    def keep_small(f, arr, *x, **k):
        return None if Path(str(f)).name in BIG else save(f, arr, *x, **k)
    np.save = keep_small                                  # router_info calls np.save on the same module object
    try:
        return R.cmd_capture(argparse.Namespace(model=a.model, set=a.set, smoke=a.smoke, cpu=a.cpu, ckpt=a.ckpt))
    finally:
        np.save = save


# ==================================================================================================== read (CPU)
def load(d: Path, ckpt: int | None = None) -> dict:
    """One capture: the layout, the loss at each depth and gate draw, and the mean of the two draws."""
    cap = json.loads((d / "capture.json").read_text())
    if not (cap["checks"]["C1_pass"] and cap["checks"]["C2_pass"]):
        raise SystemExit(f"{d}: C1 or C2 failed")
    if ckpt is not None and int(cap["checkpoint"]) != ckpt:
        raise SystemExit(f"{d}: checkpoint {cap['checkpoint']}, not {ckpt}")
    with np.load(d / "meta_arrays.npz") as m:
        lay = {k: m[k] for k in ("ids", "labels", "mods", "scored", "lengths")}
    lay["scored"] = lay["scored"].astype(bool)
    assert not lay["scored"][:, -1].any()
    with np.load(d / "ce.npz") as z:
        ce = {k: z[k] for k in z.files}
    want = {f"d{x}_s{g}" for x in (1, 2, 3) for g in (0, 1)}
    if set(ce) != want:
        raise SystemExit(f"{d}: passes {sorted(ce)}")
    lab = np.zeros(lay["mods"].shape, np.int16)           # position t predicts t + 1
    lab[:, :-1] = lay["mods"][:, 1:]
    mean = {x: np.where(lay["scored"], np.mean([ce[f"d{x}_s{g}"].astype(np.float64) for g in (0, 1)], 0), 0.0) for x in (1, 2, 3)}
    if not all(np.isfinite(v).all() for v in mean.values()):
        raise SystemExit(f"{d}: a scored loss is not finite")
    return {"cap": cap, "lay": lay, "ce": ce, "mean": mean, "kind": lab}


def same_tokens(a: dict, b: dict, shift: int = 0) -> bool:
    """The two captures hold the same tokens, labels, kinds and scored positions, row by row (shift: the control)."""
    return all(a["lay"][k].shape == b["lay"][k].shape and np.array_equal(np.roll(a["lay"][k], shift, 0), b["lay"][k])
               for k in ("ids", "labels", "mods", "scored", "lengths"))


def by_kind(u: dict) -> dict:
    """Per kind of token: tokens a row and the summed loss a row at each depth. 'images' holds E1's kinds together."""
    w, out = u["lay"]["scored"], {}
    ids = sorted(int(x) for x in np.unique(u["kind"][w]))
    for k in ids:
        m = w & (u["kind"] == k)
        out[KINDS[k]] = {"n": m.sum(1).astype(np.float64), **{x: np.where(m, u["mean"][x], 0.0).sum(1) for x in (1, 2, 3)}}
    if len(ids) > 1:
        out["images"] = {"n": w.sum(1).astype(np.float64), **{x: u["mean"][x].sum(1) for x in (1, 2, 3)}}
    return out


def boot(n: np.ndarray, x: np.ndarray, seed: int) -> dict:
    """x summed over rows, a token, with DC's 95% bootstrap over the rows that hold the kind."""
    keep = n > 0
    n, x = n[keep], x[keep]
    idx = np.random.default_rng(seed).integers(0, len(n), (N_BOOT, len(n)))
    b = x[idx].sum(1) / n[idx].sum(1)
    return {"mean": float(x.sum() / n.sum()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}


PASSES = {"second": (1, 2, 1), "third": (2, 3, 3)}         # loss at a minus at b; DC's seed offset for the pair


def gains(g: dict, seed: int) -> dict:
    return {p: boot(g["n"], g[a] - g[b], seed + o) for p, (a, b, o) in PASSES.items()}


def dc_seed(s: int, st: str, ck: int) -> int:
    return 20261222 + (0 if s == 42 else 1000) + (0 if st == "e1" else 100) + (0 if ck == 990 else 10)


def words(d42: dict, d43: dict, gap: float) -> str:
    """The rule's words for one kind and one pass, from the two seeds' differences and R42's and R43's own gap."""
    for name, s in (("worth more", 1), ("worth less", -1)):
        if all(s * d["mean"] > gap and min(s * d["lo"], s * d["hi"]) > 0 for d in (d42, d43)):
            return name
    return "no shared difference"


def cut(u: dict, rows: int, width: int) -> dict:
    """The first rows of a stored capture at another capture's width."""
    if u["lay"]["scored"][:rows, width:].any():
        raise SystemExit("a stored row is longer than the check's")
    return {"lay": {k: (v[:rows] if v.ndim == 1 else v[:rows, :width]) for k, v in u["lay"].items()},
            "ce": {k: v[:rows, :width] for k, v in u["ce"].items()}}


def card_part(new: dict, old: dict) -> dict:
    """One set: the second pass's mean gain on both sides and the largest mean |difference| in the loss a token."""
    w = new["lay"]["scored"]
    same = all(np.array_equal(new["lay"][k], old["lay"][k]) for k in ("ids", "labels", "mods", "scored", "lengths"))

    def gain(c):
        return float(np.mean([c[f"d1_s{g}"][w].astype(np.float64).mean() - c[f"d2_s{g}"][w].astype(np.float64).mean() for g in (0, 1)]))
    d = {k: float(np.abs(new["ce"][k][w].astype(np.float64) - old["ce"][k][w]).mean()) for k in new["ce"]}
    return {"tokens": int(w.sum()), "same_tokens": same, "gain_new": gain(new["ce"]), "gain_stored": gain(old["ce"]),
            "abs_ce": max(d.values()), "gain_ok": abs(gain(new["ce"]) - gain(old["ce"])) <= CARD_GAIN,
            "ce_ok": max(d.values()) <= CARD_CE}


def card_check(out: Path, ri: Path) -> dict:
    res, ok = {}, True
    for st, n in SMOKE.items():
        new = load(out / f"R42_{st}_smoke{n}", 3300)
        r, wd = new["lay"]["ids"].shape
        me, ctl = card_part(new, cut(load(ri / f"R42_{st}"), r, wd)), card_part(new, cut(load(ri / f"R43_{st}"), r, wd))
        res[st] = {"R42": me, "control_R43": ctl, "cards": [new["cap"]["card"]],
                   "ok": bool(me["same_tokens"] and me["gain_ok"] and me["ce_ok"]), "control_fails": not ctl["ce_ok"]}
        ok &= res[st]["ok"] and res[st]["control_fails"]
    return {"sets": res, "ok": bool(ok)}


def read(out: Path, ri: Path, dc: Path, ck: int, sets=("e1", "pastis")) -> dict:
    res = {"checkpoint": ck, "units": {}, "kinds": {}, "pairing": {}}
    store = {}
    for st in sets:
        for s in (42, 43):
            sfx = "" if ck == 3300 else f"_ck{ck}"
            m = load(out / f"M{s}_{st}{sfx}", ck)
            r = load((ri if ck == 3300 else dc) / f"R{s}_{st}{sfx}", ck)
            res["pairing"][f"{st}_{s}"] = {"same": same_tokens(m, r), "control_shifted": same_tokens(m, r, 1)}
            if not res["pairing"][f"{st}_{s}"]["same"] or res["pairing"][f"{st}_{s}"]["control_shifted"]:
                raise SystemExit(f"{st} seed {s}: R-mm5b's and R-mx's captures are not the same tokens, or the control passes")
            res["units"][f"M{s}_{st}"] = {"card": m["cap"]["card"], "run": m["cap"]["run_dir"], "rows": m["cap"]["n_rows"]}
            gm, gr, seed = by_kind(m), by_kind(r), dc_seed(s, st, ck)
            for k in gm:
                n = gm[k]["n"].sum()
                store[k, s] = {"tokens": int(n), "mm5b": gains(gm[k], seed), "mx": gains(gr[k], seed),
                               "ce2": {"mm5b": float(gm[k][2].sum() / n), "mx": float(gr[k][2].sum() / n)},
                               "diff": {p: boot(gm[k]["n"], (gm[k][a] - gm[k][b]) - (gr[k][a] - gr[k][b]), seed + o)
                                        for p, (a, b, o) in PASSES.items()}}
    for k in dict.fromkeys(k for k, _ in store):
        x = {s: store[k, s] for s in (42, 43)}
        gap = {p: abs(x[42]["mx"][p]["mean"] - x[43]["mx"][p]["mean"]) for p in PASSES}
        res["kinds"][k] = {"seeds": x, "gap_mx": gap, "read": k not in NOT_READ,
                           "words": {p: words(x[42]["diff"][p], x[43]["diff"][p], gap[p]) for p in PASSES}}
    return res


def dc_agrees(res: dict, table: Path) -> dict:
    """R-mx's own numbers, recomputed here, against DC's stored table: means and interval ends (largest difference)."""
    t, worst, n = json.loads(table.read_text()), 0.0, 0
    for k, v in res["kinds"].items():
        for s in (42, 43):
            g = t[f"R{s}_{'pastis' if k == 'PASTIS' else 'e1'}_{res['checkpoint']}"]["groups"]["all" if k == "images" else k]["diffs"]
            a, b = v["seeds"][s]["mx"]["second"], g["d1-d2"]
            worst = max(worst, *(abs(a[q] - b[q]) for q in ("mean", "lo", "hi")))
            a, b = v["seeds"][s]["mx"]["third"], g["d3-d2"]
            worst, n = max(worst, abs(a["mean"] + b["mean"]), abs(a["lo"] + b["hi"]), abs(a["hi"] + b["lo"])), n + 2
    return {"compared": n, "largest_difference": worst, "ok": worst < 1e-9}


def fmt(x: dict) -> str:
    return f"{x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"


def report(res: dict, card: dict, dc: dict) -> str:
    L = [f"# Point 5: the old tasks' forced depths, R-mm5b beside R-mx, checkpoint {res['checkpoint']} (descriptive, no verdict)", "",
         "Nats a token, averaged over two gate draws; brackets are DC's 95% bootstrap over rows. Seed 42, then seed 43. The "
         "difference is R-mm5b minus R-mx, same seed, same tokens, same resampled rows.", ""]
    for p, what in (("second", "The second pass's gain (loss at 1 pass minus at 2)"), ("third", "The third pass's gain (loss at 2 passes minus at 3)")):
        L += [f"## {what}", "", "| kind | tokens | R-mm5b | R-mx | difference | R42-R43 gap | reading |", "|---|---|---|---|---|---|---|"]
        for k, v in res["kinds"].items():
            x = v["seeds"]
            w = v["words"][p] if v["read"] else "shown, not read"
            w = w if card["ok"] else "card check failed: not read"
            L.append(f"| {k} | {x[42]['tokens']} | {fmt(x[42]['mm5b'][p])}; {fmt(x[43]['mm5b'][p])} | {fmt(x[42]['mx'][p])}; {fmt(x[43]['mx'][p])} | "
                     f"{fmt(x[42]['diff'][p])}; {fmt(x[43]['diff'][p])} | {v['gap_mx'][p]:.4f} | {w} |")
        L.append("")
    L += ["## The loss at 2 passes", "", "| kind | R-mm5b | R-mx | difference |", "|---|---|---|---|"]
    for k, v in res["kinds"].items():
        c = {s: v["seeds"][s]["ce2"] for s in (42, 43)}
        L.append(f"| {k} | {c[42]['mm5b']:.4f}; {c[43]['mm5b']:.4f} | {c[42]['mx']:.4f}; {c[43]['mx']:.4f} | "
                 f"{c[42]['mm5b'] - c[42]['mx']:+.4f}; {c[43]['mm5b'] - c[43]['mx']:+.4f} |")
    L += ["", "## Checks", ""]
    for st, c in card["sets"].items():
        a, b = c["R42"], c["control_R43"]
        L.append(f"- Card check, {st}: {'ok' if c['ok'] else 'FAILED'}. R42 on {c['cards'][0]} against its stored capture, {a['tokens']} tokens: "
                 f"second pass {a['gain_new']:+.5f} against {a['gain_stored']:+.5f}, loss a token apart by {a['abs_ce']:.4f}. "
                 f"Control, R43's capture: {b['abs_ce']:.4f} apart ({'fails, as it must' if c['control_fails'] else 'PASSES: the check cannot fail'}).")
    L.append(f"- Pairing: every unit holds R-mx's tokens; shifted by one row, none does.")
    L.append(f"- R-mx's numbers against DC's stored table: {dc['compared']} intervals, largest difference {dc['largest_difference']:.1e} "
             f"({'ok' if dc['ok'] else 'NOT the same'}).")
    return "\n".join(L) + "\n"


def cmd_read(a) -> int:
    out, ri, dc = Path(a.out), Path(a.ri), Path(a.dc)
    card = card_check(out, ri)
    res = read(out, ri, dc, a.ckpt)
    agree = dc_agrees(res, Path(a.table))
    if not agree["ok"]:
        raise SystemExit(f"R-mx's numbers do not reproduce DC's table: {agree}")
    d = Path(a.to) / f"ck{a.ckpt}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "read.json").write_text(json.dumps({"read": res, "card": card, "dc": agree}, indent=1))
    (d / "read.md").write_text(report(res, card, agree))
    print((d / "read.md").read_text())
    return 0


# ================================================================================================ selftest (CPU)
def plant(d: Path, rows: int, kinds: list, gain, seed: int, ckpt: int = 3300, noise: float = 0.0, seq: int = 0, base: float = 0.0) -> None:
    """A capture whose second pass is worth gain[kind] on average: 20-token blocks of each kind behind one delimiter each."""
    d.mkdir(parents=True)
    T, W = 20, len(kinds) * 21 + 1
    tok = np.random.default_rng(5000 + seq)               # the tokens: the same for every model on one set
    mods, sc = np.zeros((rows, W), np.int8), np.zeros((rows, W), bool)
    for i, k in enumerate(kinds):
        mods[:, 1 + i * 21:1 + i * 21 + T] = k
        sc[:, i * 21:i * 21 + T] = True
    ids = tok.integers(1, 1000, (rows, W)).astype(np.int32)
    r = np.random.default_rng(seed)
    kind = np.zeros((rows, W), np.int16)
    kind[:, :-1] = mods[:, 1:]
    g = np.vectorize(lambda k: gain.get(int(k), 0.0))(kind)
    lvl = base + r.normal(5, 1, (rows, W))
    ce = {}
    for s in (0, 1):
        e = r.normal(0, 0.01, (3, rows, W))
        ce[f"d1_s{s}"], ce[f"d2_s{s}"], ce[f"d3_s{s}"] = lvl + e[0], lvl - g + e[1], lvl - g + e[2]
    if noise:
        ce = {k: v + r.normal(0, noise, v.shape) for k, v in ce.items()}
    np.savez(d / "ce.npz", **{k: v.astype(np.float32) for k, v in ce.items()})
    np.savez(d / "meta_arrays.npz", ids=ids, labels=ids, mods=mods, scored=sc, lengths=np.full(rows, W))
    (d / "capture.json").write_text(json.dumps({"checks": {"C1_pass": True, "C2_pass": True}, "checkpoint": ckpt, "card": "planted",
                                                "run_dir": str(d), "n_rows": rows}))


def selftest() -> int:
    import shutil
    import tempfile
    n_ok = n = 0

    def ok(name, cond):
        nonlocal n_ok, n
        n, n_ok = n + 1, n_ok + bool(cond)
        print(("ok  " if cond else "FAIL"), name)

    def refuses(f) -> bool:
        try:
            f()
        except SystemExit:
            return True
        return False
    d = lambda m, lo, hi: {"mean": m, "lo": lo, "hi": hi}                                                   # noqa: E731
    ok("words: more on both seeds", words(d(.005, .003, .007), d(.004, .002, .006), .002) == "worth more")
    ok("words: less on both seeds", words(d(-.005, -.007, -.003), d(-.004, -.006, -.002), .002) == "worth less")
    ok("words: seeds of opposite sign", words(d(.005, .003, .007), d(-.004, -.006, -.002), .002) == "no shared difference")
    ok("words: one interval holds 0", words(d(.005, .003, .007), d(.004, -.001, .009), .002) == "no shared difference")
    ok("words: under the seeds' own gap", words(d(.005, .003, .007), d(.004, .002, .006), .0045) == "no shared difference")
    tmp = Path(tempfile.mkdtemp())
    try:
        ri, out, dc = tmp / "ri", tmp / "out", tmp / "dc"
        E, P = [1, 4, 6], [10]
        base = {42: {1: .020, 4: .020, 6: .020, 10: .024}, 43: {1: .022, 4: .021, 6: .021, 10: .023}}
        plus = {42: {1: .010, 4: -.010, 6: .010, 10: 0.}, 43: {1: .010, 4: -.010, 6: -.010, 10: 0.}}
        for s in (42, 43):
            for st, ks, q in (("e1", E, 1), ("pastis", P, 2)):
                plant(ri / f"R{s}_{st}", 60, ks, base[s], 100 * s + q, seq=q)
                plant(out / f"M{s}_{st}", 60, ks, {k: base[s][k] + plus[s][k] for k in ks}, 100 * s + q + 50, seq=q, base=.1)
        r = read(out, ri, dc, 3300)
        w = {k: v["words"]["second"] for k, v in r["kinds"].items()}
        ok("read: +0.010 on both seeds is 'worth more'", w["S2L2A"] == "worth more")
        ok("read: -0.010 on both seeds is 'worth less'", w["DEM"] == "worth less")
        ok("read: opposite seeds share nothing", w["LULC"] == "no shared difference")
        ok("read: no planted difference on PASTIS, none read", w["PASTIS"] == "no shared difference")
        ok("read: the third pass, planted at 0, is read as nothing anywhere", all(v["words"]["third"] == "no shared difference" for v in r["kinds"].values()))
        ok("read: the planted gains come back within 0.002", all(abs(r["kinds"][KINDS[k]]["seeds"][s]["mx"]["second"]["mean"] - base[s][k]) < .002
                                                                 for s in (42, 43) for k in (1, 4, 6, 10)))
        ok("read: the difference equals the two gains' difference", all(abs(x["diff"][p]["mean"] - x["mm5b"][p]["mean"] + x["mx"][p]["mean"]) < 1e-12
                                                                        for v in r["kinds"].values() for x in v["seeds"].values() for p in PASSES))
        ok("pairing: same tokens, and not when shifted by a row", all(v["same"] and not v["control_shifted"] for v in r["pairing"].values()))
        with np.load(out / "M43_pastis/meta_arrays.npz") as z:
            m = {k: z[k] for k in z.files}
        good = m["ids"].copy()
        m["ids"][3, 4] += 1
        np.savez(out / "M43_pastis/meta_arrays.npz", **m)
        ok("pairing: one changed token is refused", refuses(lambda: read(out, ri, dc, 3300)))
        np.savez(out / "M43_pastis/meta_arrays.npz", **{**m, "ids": good})
        c = json.loads((out / "M42_e1/capture.json").read_text())
        (out / "M42_e1/capture.json").write_text(json.dumps({**c, "checkpoint": 990}))
        ok("load: another checkpoint is refused", refuses(lambda: read(out, ri, dc, 3300)))
        (out / "M42_e1/capture.json").write_text(json.dumps({**c, "checks": {"C1_pass": False, "C2_pass": True}}))
        ok("load: a capture that failed C1 is refused", refuses(lambda: read(out, ri, dc, 3300)))
        (out / "M42_e1/capture.json").write_text(json.dumps(c))

        def recard(shift_gain: float, noise: float) -> dict:
            for st, k in SMOKE.items():
                dst, rows = out / f"R42_{st}_smoke{k}", 20
                shutil.rmtree(dst, ignore_errors=True)
                dst.mkdir()
                u, rg = load(ri / f"R42_{st}"), np.random.default_rng(9)
                np.savez(dst / "meta_arrays.npz", **{q: v[:rows] for q, v in u["lay"].items()})
                np.savez(dst / "ce.npz", **{q: (v[:rows] + rg.normal(0, noise, v[:rows].shape) + (shift_gain if q[1] == "1" else 0)).astype(np.float32)
                                            for q, v in u["ce"].items()})
                (dst / "capture.json").write_text(json.dumps({**u["cap"], "card": "another card"}))
            return card_check(out, ri)
        c1 = recard(0.0, 0.005)
        ok("card: the same model with small rounding passes", c1["ok"])
        ok("card: the control, another seed's capture, fails", all(v["control_fails"] for v in c1["sets"].values()))
        ok("card: a gain moved by 0.003 fails", not recard(0.003, 0.005)["ok"])
        ok("card: a loss 0.1 a token apart fails", not recard(0.0, 0.13)["ok"])
    finally:
        shutil.rmtree(tmp)
    print(f"selftest {n_ok}/{n}")
    return 0 if n_ok == n else 1


def main() -> int:
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("capture")
    c.add_argument("--model", choices=("M42", "M43", "R42", "R43"), required=True)
    c.add_argument("--set", choices=("e1", "pastis"), required=True)
    c.add_argument("--ckpt", type=int, default=3300)
    c.add_argument("--smoke", type=int, default=0)
    c.add_argument("--cpu", action="store_true")
    r = sp.add_parser("read")
    r.add_argument("--ckpt", type=int, default=3300)
    r.add_argument("--out", default=str(OUT), help="this file's captures")
    r.add_argument("--ri", default=str(RI3300), help="R-mx's captures at 3300")
    r.add_argument("--dc", default=str(DC990), help="R-mx's captures at 990")
    r.add_argument("--table", default=str(DC_TABLE), help="DC's stored table, which R-mx's numbers must reproduce")
    r.add_argument("--to", default=str(OUT / "read"))
    sp.add_parser("selftest")
    a = p.parse_args()
    if a.cmd == "selftest":
        return selftest()
    return {"capture": cmd_capture, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
