#!/usr/bin/env python
"""Paper C, consistency thread, Step 6, 6.13, E7's arm T2: arm T's U-Net on the image rebuilt from E4's 2x S2L2A tokens
(docs/plans/paper_c_mm5b_accuracy.md, 6.13). Everything but the image is consistency_step6_pix.py's, imported unchanged.

A crop's image: its four 112 px quadrants, each a 224 px tile of 196 tokens, decoded, stitched to 448 px, averaged 2x2 to 224.

`mor` env, but for `read` (.venv):
    index               CPU  each crop's four tiles: E4's row, or a place among the missing ones (written to pix/t2x/)
    gate                CPU  J7 (the tiles are the crops' own pixels, stitched right), J8 (the index)
    encode --expect-gpu GPU  the missing tiles, with E4's functions, into pix/t2x/; first J9 (E4's own tiles re-encode)
    steps  --expect-gpu GPU  10 or 50 steps, and what the image's making costs, on J5's 64 training crops
    decode --expect-gpu GPU  cache/T2.npy; resumable; ends with every crop against its own pixels
    train | predict --expect-gpu    pix's own, arm T2
    read                CPU  T2 - T and the numbers beside it

E4's root (/data/enric/data/mm5b_r5x2) is read only.
J7  up (by quadrant) and averaged down, a crop is its cached pixels to within the blur (control: two quadrants swapped);
    with nearest up it is the crop exactly
J8  every crop has its four tiles, in E4's quadrant order, at its own place (control: a tile one crop over)
J9  64 of E4's tiles re-encode to its stored tokens, at least 99.9% equal (control: the next tile's)
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consistency_step6_pix as X  # noqa: E402

D2 = X.OUT / "t2x"
R2 = Path("/data/enric/data/mm5b_r5x2/mm5b/tok")
ARM, HALF, CPB = "T2", 112, X.BATCH // 4                         # 8 crops a decode batch
put, sha, now = X.put, X.sha, X.now


def stitch(t: np.ndarray) -> np.ndarray:
    """(n, 4, B, h, h), quadrants q = 2r + c -> (n, B, 2h, 2h)."""
    return np.concatenate([np.concatenate([t[:, 0], t[:, 1]], -1), np.concatenate([t[:, 2], t[:, 3]], -1)], -2)


def down(x: np.ndarray) -> np.ndarray:
    """2 x 2 averages of the last two axes, float32."""
    x = np.asarray(x, np.float32)
    return 0.25 * (x[..., 0::2, 0::2] + x[..., 1::2, 0::2] + x[..., 0::2, 1::2] + x[..., 1::2, 1::2])


def quads_of(c):
    """The crops' tiles as E4's raw_quads takes them: rows (scene, y0, x0, k = 0), four a crop, crop-major then q."""
    import pandas as pd
    r = c.loc[c.index.repeat(4)].reset_index(drop=True)
    q = np.tile(np.arange(4), len(c))
    return pd.DataFrame({"scene": r.scene, "y0": r.y0 + HALF * (q // 2), "x0": r.x0 + HALF * (q % 2), "k": 0, "quad": q,
                         "crop": r.row, "split": r.split, "py": r.y0, "px": r.x0})


def tiles_input(rows, scenes, device: str):
    """E4's encoder input of tiles: (n, 12, 224, 224), standardized."""
    import consistency_step6_root2x as R
    raw, sub = R.raw_quads(rows, scenes)
    return R.encoder_input_2x(raw, sub, device)


def load_index():
    import pandas as pd
    f = D2 / "tiles.parquet"
    m = json.loads((D2 / "tiles.json").read_text())
    if sha(f) != m["sha256"]:
        raise SystemExit("tiles.parquet changed")
    return pd.read_parquet(f)


def cmd_index(a) -> int:
    import pandas as pd
    _, c = X.crops()
    t = quads_of(c)
    v = pd.read_parquet(R2 / "views.parquet")
    i = pd.read_parquet(R2 / "inputs.parquet")
    v = v[v.k == 0].merge(i[["view", "row"]], on="view", validate="1:1")
    key = {(s, y, x): (r, q, sp, py, px) for s, y, x, r, q, sp, py, px in zip(v.scene, v.y0, v.x0, v.row, v.quad, v.split, v.parent_y0, v.parent_x0)}
    if len(key) != len(v):
        raise SystemExit("two of E4's tiles share a place")
    hit = [key.get(k) for k in zip(t.scene, t.y0, t.x0)]
    bad = [j for j, h in enumerate(hit) if h and h[1:] != (t.quad[j], t.split[j], t.py[j], t.px[j])]
    if bad:
        raise SystemExit(f"{len(bad)} tiles are another quadrant, role or parent in E4's root")
    t["row2x"] = [h[0] if h else -1 for h in hit]
    miss = t.row2x < 0
    t["own"] = np.where(miss, np.cumsum(miss) - 1, -1)
    D2.mkdir(parents=True, exist_ok=True)
    t.to_parquet(D2 / "tiles.parquet")
    r = {"when": now(), "tiles": len(t), "missing": int(miss.sum()), "missing_by_split": t[miss].split.value_counts().to_dict(),
         "sha256": sha(D2 / "tiles.parquet"), "code_sha256": sha(__file__)}
    put(D2 / "tiles.json", r)
    print(json.dumps(r))
    return 0


def tokens_of(t) -> np.ndarray:
    """(len(t), 196) uint16: E4's stored tokens, or ours where E4 has none."""
    e4 = np.load(R2 / "S2L2A_tok224" / "tokens.npy", mmap_mode="r")
    out = np.zeros((len(t), 196), np.uint16)
    h = (t.row2x >= 0).to_numpy()
    if h.any():
        out[h] = e4[t.row2x[h].to_numpy()]
    if (~h).any():
        m = json.loads((D2 / "own.json").read_text())
        if sha(D2 / "own_tokens.npy") != m["sha256"]:
            raise SystemExit("own_tokens.npy changed")
        out[~h] = np.load(D2 / "own_tokens.npy")[t.own[~h].to_numpy()]
    return out


def updown_input(rows4, scenes) -> tuple:
    """The crops' ten bands from their 2x tiles without the tokenizer: at 448 px, and averaged down."""
    x = tiles_input(rows4, scenes, "cpu")[:, X.ten_index()].numpy()
    hi = stitch(x.reshape(-1, 4, *x.shape[1:]))
    return hi, down(hi)


def rmse(p, q) -> float:
    return float(np.sqrt(((np.asarray(p, np.float32) - np.asarray(q, np.float32)) ** 2).mean((1, 2, 3))).mean())


def cmd_gate(a) -> int:
    import mm5b_root as MR
    _, c = X.crops()
    t = load_index()
    P = np.load(X.CACHE / "P.npy", mmap_mode="r")
    pick = np.sort(np.random.default_rng(1).choice(len(c), 32, False))
    sel = t[t.crop.isin(pick)]
    p = np.asarray(P[pick], np.float32)
    _, ud = updown_input(sel, MR.Scenes())
    # the exact blur of a bilinear 2x up and a 2 x 2 average: 1/8, 3/4, 1/8 per axis, edges held, each quadrant alone
    def blur(z):
        for ax in (-1, -2):
            z = np.moveaxis(z, ax, -1)
            w = np.concatenate([z[..., :1], z, z[..., -1:]], -1)
            z = np.moveaxis(0.125 * w[..., :-2] + 0.75 * w[..., 1:-1] + 0.125 * w[..., 2:], -1, ax)
        return z
    cut = lambda z: np.stack([z[..., :HALF, :HALF], z[..., :HALF, HALF:], z[..., HALF:, :HALF], z[..., HALF:, HALF:]], 1)
    qs = cut(p)
    want = stitch(blur(qs))
    nearest = down(stitch(np.repeat(np.repeat(qs, 2, -1), 2, -2)))
    swapped = down(stitch(np.repeat(np.repeat(qs[:, [1, 0, 2, 3]], 2, -1), 2, -2)))
    gap, c_gap = float(np.abs(ud - want).max()), rmse(stitch(blur(qs[:, [1, 0, 2, 3]])), ud)
    lim = 4e-3 * max(1.0, float(np.abs(p).max()))                                # float16 storage of P at its largest value
    j7 = {"ok": gap <= lim and float(np.abs(nearest - p).max()) <= 1e-5 and float(np.abs(swapped - p).max()) > 0.1 and c_gap > 10 * rmse(want, ud),
          "updown_max_gap": gap, "limit": lim, "nearest_max_gap": float(np.abs(nearest - p).max()), "ctrl_swapped_rmse": c_gap, "rmse": rmse(want, ud),
          "blur_rmse": rmse(ud, p)}
    q = t.quad.to_numpy().reshape(-1, 4)
    place = lambda z: bool((z.y0 == z.py + HALF * (z.quad // 2)).all() and (z.x0 == z.px + HALF * (z.quad % 2)).all()
                           and np.array_equal(z.py.to_numpy(), np.repeat(c.y0.to_numpy(), 4)) and np.array_equal(z.px.to_numpy(), np.repeat(c.x0.to_numpy(), 4))
                           and np.array_equal(z.scene.to_numpy(), np.repeat(c.scene.to_numpy(), 4)))
    moved = t.copy()
    moved[["y0", "x0", "scene"]] = np.roll(t[["y0", "x0", "scene"]].to_numpy(), 4, 0)
    one = ((t.row2x >= 0) ^ (t.own >= 0)).all()
    j8 = {"ok": bool(len(t) == 4 * len(c) and (q == np.arange(4)).all() and place(t) and not place(moved) and one
                     and t.row2x[t.row2x >= 0].is_unique and sorted(t.own[t.own >= 0]) == list(range(int((t.own >= 0).sum())))),
          "tiles": len(t), "missing": int((t.own >= 0).sum())}
    ok = j7["ok"] and j8["ok"]
    put(D2 / "gate.json", {"when": now(), "ok": bool(ok), "code_sha256": sha(__file__), "pix_sha256": sha(X.__file__), "J7": j7, "J8": j8})
    print(json.dumps({"J7": j7, "J8": j8}, indent=1), "\ngate", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_encode(a) -> int:
    import torch
    import mm5b_root as MR
    gpu = X.card(a.expect_gpu)
    sys.path.insert(0, str(X.REPO / "eo" / "scripts"))
    from tokenize_geobench import encode_fixed
    t = load_index()
    e4 = json.loads((R2 / "S2L2A_tok224" / "metadata.json").read_text())
    if e4["gpu"] != gpu:
        raise SystemExit(f"E4's tokens were made on {e4['gpu']}")
    tok, _ = X.tokenizer()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    sc = MR.Scenes()
    have = t[t.row2x >= 0]
    s = have.iloc[np.sort(np.random.default_rng(0).choice(len(have), 64, False))]
    got, want = encode_fixed(tok, tiles_input(s, sc, "cuda")), tokens_of(s.reset_index(drop=True))
    eq, ctl = float((got == want).mean()), float((got == np.roll(want, 1, 0)).mean())
    j9 = {"ok": eq >= 0.999 and ctl < 0.5, "equal": eq, "ctrl_next_tile": ctl}
    print("J9", json.dumps(j9), flush=True)
    if not j9["ok"]:
        put(D2 / "own_failed.json", j9)
        return 1
    miss = t[t.own >= 0].sort_values("own")
    out, t0 = np.zeros((len(miss), 196), np.uint16), time.time()
    for _, g in miss.groupby("scene", sort=False):
        for i in range(0, len(g), 256):
            ch = g.iloc[i:i + 256]
            z = encode_fixed(tok, tiles_input(ch, sc, "cuda"))
            assert z.min() >= 0 and z.max() < 15360
            out[ch.own.to_numpy()] = z.astype(np.uint16)
    np.save(D2 / "own_tokens.tmp.npy", out)
    os.replace(D2 / "own_tokens.tmp.npy", D2 / "own_tokens.npy")
    put(D2 / "own.json", {"when": now(), "gpu": gpu, "tiles": len(out), "J9": j9, "seconds": time.time() - t0,
                          "distinct_rows": int(len(np.unique(out, axis=0))), "sha256": sha(D2 / "own_tokens.npy"), "code_sha256": sha(__file__)})
    print(f"encoded {len(out)} tiles in {time.time() - t0:.0f} s", flush=True)
    return 0


def decode_tiles(tok, sched, codes: np.ndarray, index0: int, steps: int) -> np.ndarray:
    """(m, 10, 224, 224) float16 of m tiles, batch 32, batch b seeded by index0 + b."""
    return np.concatenate([X.decode_batch(tok, sched, codes[i:i + X.BATCH], index0 + i // X.BATCH, steps) for i in range(0, len(codes), X.BATCH)])


def cmd_steps(a) -> int:
    import mm5b_root as MR
    gpu = X.card(a.expect_gpu)
    j5 = json.loads((X.OUT / "steps.json").read_text())
    rows = np.asarray(j5["rows"])                                                # J5's 64 training crops
    t = load_index()
    sel = t[t.crop.isin(rows)].reset_index(drop=True)
    assert len(sel) == 256 and np.array_equal(sel.crop.to_numpy()[::4], rows) and (sel.split == "train").all()
    P = np.load(X.CACHE / "P.npy", mmap_mode="r")[rows].astype(np.float32)
    hi, ud = updown_input(sel, MR.Scenes())
    tok, sched = X.tokenizer()
    codes, e, tile, sec = tokens_of(sel), {}, {}, {}
    for s in (10, 50):
        t0 = time.time()
        z = stitch(decode_tiles(tok, sched, codes, 0, s).reshape(64, 4, 10, 224, 224))
        sec[s] = (time.time() - t0) / 256
        y = down(z)
        tile[s], e[f"T2_{s}"], e[f"T2_{s}_next_crop"] = rmse(z, hi), rmse(y, P), rmse(y, np.roll(P, 1, 0))
        print(s, tile[s], e[f"T2_{s}"], flush=True)
    lim = 1 + X.STEPS_TOL
    steps = 10 if tile[10] <= lim * tile[50] and e["T2_10"] <= lim * e["T2_50"] else 50
    # what the image's making costs, against the same pixels
    ct = np.load(X.TOK / "S2L2A_tok224" / "tokens.npy", mmap_mode="r")
    _, c = X.crops()
    ct = np.asarray(ct[c.view.to_numpy()[rows]])
    draws = [decode_tiles(tok, sched, ct, 1000 * (d + 1), j5["steps"]).astype(np.float32) for d in range(4)]
    mean4 = sum(draws) / 4
    up = lambda z: down(__import__("torch").nn.functional.interpolate(__import__("torch").from_numpy(z), scale_factor=2, mode="bilinear", align_corners=False).numpy())
    e.update(updown_pixels=rmse(ud, P), T=float(np.mean([rmse(d, P) for d in draws])), T_mean_of_4=rmse(mean4, P), T_blurred=rmse(up(draws[0]), P),
             T_mean_of_4_blurred=rmse(up(mean4), P))
    k = f"T2_{steps}"
    ok = all(e[f"T2_{s}"] < e[f"T2_{s}_next_crop"] for s in (10, 50))
    r = {"when": now(), "gpu": gpu, "ok": bool(ok), "steps": steps, "tile_rmse_z": tile, "rmse_z": e, "seconds_per_tile": sec,
         "hours_at_50": sec[50] * len(t) / 3600,
         "cleaner_rebuild_possible": bool(min(e["T_mean_of_4"], e["T_blurred"], e["T_mean_of_4_blurred"]) <= e[k]), "code_sha256": sha(__file__)}
    put(D2 / "steps.json", r)
    print(json.dumps(r), flush=True)
    return 0 if ok else 1


def cmd_decode(a) -> int:
    gpu = X.card(a.expect_gpu)
    st = json.loads((D2 / "steps.json").read_text())
    if not st["ok"] or st["steps"] != 10:
        raise SystemExit("6.13: 10 steps are not good enough, so the orchestrator is asked first")
    _, c = X.crops()
    codes = tokens_of(load_index()).reshape(len(c), 4, 196)
    if (codes.reshape(-1, 196).max(1) == 0).any():
        raise SystemExit("a tile without tokens")
    part, done_f = X.CACHE / "T2.part.npy", X.CACHE / "T2_done.json"
    nb = math.ceil(len(c) / CPB)
    fresh = {"batches": 0, "steps": st["steps"], "gpu": gpu, "codes_sha256": hashlib.sha256(codes.tobytes()).hexdigest()}
    done = json.loads(done_f.read_text()) if done_f.exists() and part.exists() else fresh
    if {k: v for k, v in done.items() if k != "batches"} != {k: v for k, v in fresh.items() if k != "batches"}:
        raise SystemExit("the partial decode used other settings or tokens")
    x = np.lib.format.open_memmap(part, mode="r+" if done["batches"] else "w+", dtype=np.float16, shape=(len(c), X.NB, 224, 224))
    tok, sched = X.tokenizer()
    t0, b0 = time.time(), done["batches"]
    for b in range(b0, nb):
        s = slice(b * CPB, min((b + 1) * CPB, len(c)))
        z = X.decode_batch(tok, sched, codes[s].reshape(-1, 196), b, st["steps"])
        x[s] = down(stitch(z.reshape(-1, 4, X.NB, 224, 224))).astype(np.float16)
        if b % 40 == 39 or b == nb - 1:
            x.flush()
            done["batches"] = b + 1
            put(done_f, done)
            print(f"  {b + 1}/{nb} batches, {(time.time() - t0) / (b + 1 - b0) / X.BATCH:.3f} s a tile", flush=True)
    del x
    os.replace(part, X.CACHE / "T2.npy")
    X.stats(ARM, c)
    return check(c)


def check(c) -> int:
    """Every crop, quadrant by quadrant on B8A, against its own pixels: none empty, none nearer to a shifted quadrant's on average."""
    P, T2 = (np.load(X.CACHE / f"{k}.npy", mmap_mode="r") for k in ("P", ARM))
    b, n = X.TEN.index("B8A"), len(c)
    own, oth, flat = np.zeros((n, 4)), np.zeros((n, 4)), np.zeros((n, 4), bool)
    cut = lambda z: np.stack([z[:HALF, :HALF], z[:HALF, HALF:], z[HALF:, :HALF], z[HALF:, HALF:]])
    for i in range(n):
        p, q = cut(np.asarray(P[i, b], np.float32)), cut(np.asarray(T2[i, b], np.float32))
        own[i], oth[i] = np.sqrt(((p - q) ** 2).mean((1, 2))), np.sqrt(((np.roll(p, 1, 0) - q) ** 2).mean((1, 2)))
        flat[i] = ~np.isfinite(q).all((1, 2)) | (q.std((1, 2)) < 1e-3)
    r = {"when": now(), "own_rmse": float(own.mean()), "next_quadrant_rmse": float(oth.mean()), "worst": float(own.max()), "empty": int(flat.sum()),
         "share_nearer_own": float((own < oth).mean()), "by_quadrant": own.mean(0).tolist()}
    r["ok"] = r["empty"] == 0 and r["own_rmse"] < 0.6 * r["next_quadrant_rmse"] and r["share_nearer_own"] > 0.95
    put(X.CACHE / "T2_check.json", r)
    print(json.dumps(r), flush=True)
    return 0 if r["ok"] else 1


def reading(d: dict, cleaner: bool) -> str:
    """6.13's reading, fixed before any number."""
    if d["delta"] >= X.MARGIN and d["ci"][0] > 0:
        return ("finer sampling with the same tokenizer recovers part of the loss for this network; E4's level result points to our decoder, its training "
                "or E4's smaller view, not separated" + ("; the gain may be a cleaner rebuild and not more information in the tokens" if cleaner else ""))
    return "not separated: this test gives no support for zooming as a fix, and does not show that zooming cannot help"


def cmd_read(a) -> int:
    import consistency_step6_head as H
    import consistency_step6_read as R
    _, v, scene, S, truth, _, _ = H.setup()
    W = R.boot_weights(S)
    vh = hashlib.sha256(v.view.to_numpy(np.int64).tobytes()).hexdigest()
    old = json.loads((X.OUT / "read_PT.json").read_text())
    M, per, wrong, runs = {}, {}, {}, {}
    e6 = np.load(X.E6 / "read_cms.npz")
    M["head"], per["head"] = {lv: R.miou_stat(e6[f"full_{lv}"], W) for lv in (1, 2, 3)}, e6["full_3"]
    for arm in ("P", "T", ARM):
        d = X.OUT / f"run_{arm}" / "maps"
        m = json.loads((d / "metadata.json").read_text())
        if m["n"] != len(v) or m["views_sha256"] != vh or any(sha(d / f"{k}_L3.npy") != h for k, h in m["maps_sha256"].items()):
            raise SystemExit(f"{d}: not this read's maps")
        cm, w = (H.scene_cms(np.load(d / f"{k}_L3.npy", mmap_mode="r"), truth, scene, S) for k in ("full", "wrong"))
        M[arm], per[arm] = {lv: R.miou_stat(cm[lv], W) for lv in (1, 2, 3)}, cm[3]
        wrong[arm] = {"miou": 100 * R.miou_stat(w[3], W)[0], "ok": bool(R.miou_stat(w[3], W)[0] < 0.5 * M[arm][3][0])}
        runs[arm] = {k: q for k, q in json.loads((X.OUT / f"run_{arm}" / "done.json").read_text()).items() if k in ("steps", "best", "fired", "hist", "train_loss", "skipped", "init_sha256", "views")}
    miou = {k: {f"L{lv}": 100 * float(x[lv][0]) for lv in (1, 2, 3)} for k, x in M.items()}
    # the scorer: P, T and the head as read before
    same_read = all(abs(miou[k][l] - old["miou"][k][l]) < 1e-9 for k in ("head", "P", "T") for l in ("L1", "L2", "L3"))
    n = min(len(runs[k]["views"]) for k in ("T", ARM))
    alike = runs["T"]["init_sha256"] == runs[ARM]["init_sha256"] and all(runs["T"]["views"][str(e)] == runs[ARM]["views"][str(e)] for e in range(n))
    if not same_read or not alike:
        raise SystemExit(f"earlier read reproduced: {same_read}; same start and views as T: {alike}")
    df = lambda p, q: {f"L{lv}": {"delta": 100 * float(M[p][lv][0] - M[q][lv][0]), "ci": [100 * float(x) for x in R.interval(M[p][lv][1] - M[q][lv][1])]} for lv in (1, 2, 3)}
    D = {f"{p} - {q}": df(p, q) for p, q in ((ARM, "T"), ("P", ARM), (ARM, "head"), ("P", "T"))}
    st, ok = json.loads((D2 / "steps.json").read_text()), all(x["ok"] for x in wrong.values())
    rd = reading(D["T2 - T"]["L3"], st["cleaner_rebuild_possible"]) if ok else "invalid: a wrong-image control failed"
    iou = lambda m: 100 * np.diagonal(m.sum(0)) / np.maximum(m.sum(0).sum(0) + m.sum(0).sum(1) - np.diagonal(m.sum(0)), 1)
    cl = {k: dict(zip(H.NAMES3, iou(x).tolist())) for k, x in per.items()}
    put(X.OUT / "read_T2.json", {"when": now(), "code_sha256": sha(__file__), "controls_ok": ok, "wrong_input": wrong, "miou": miou, "differences": D,
                                 "making": st, "check": json.loads((X.CACHE / "T2_check.json").read_text()), "runs": runs, "reading": rd, "classes": cl})
    f = lambda x: f"{x['delta']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"
    md = [f"# E7's arm T2: the U-Net on the image rebuilt from E4's 2x tokens ({now()})", "", "| | L1 | L2 | L3 |", "|---|---|---|---|"]
    md += [f"| {k} | " + " | ".join(f"{x[l]:.2f}" for l in ("L1", "L2", "L3")) + " |" for k, x in miou.items()]
    md += [f"| {k} | " + " | ".join(f(x[l]) for l in ("L1", "L2", "L3")) + " |" for k, x in D.items()]
    md += ["", f"**Reading (6.13): {rd}**", "", f"Another crop's image at L3: { {k: round(x['miou'], 2) for k, x in wrong.items()} }; controls ok: {ok}", "",
           "Error against the pixels on 64 training crops (RMSE, standardized): " + ", ".join(f"{k} {x:.3f}" for k, x in st["rmse_z"].items()), "",
           "| L3 class | " + " | ".join(per) + " |", "|---" * (len(per) + 1) + "|"]
    md += [f"| {n} | " + " | ".join(f"{cl[k][n]:.1f}" for k in per) + " |" for n in H.NAMES3]
    (X.OUT / "read_T2.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("index", "gate", "read"):
        sub.add_parser(n)
    for n in ("encode", "steps", "decode", "train", "predict"):
        sub.add_parser(n).add_argument("--expect-gpu", default="TITAN V")
    a = ap.parse_args()
    if a.cmd in ("train", "predict"):
        return {"train": X.cmd_train, "predict": X.cmd_predict}[a.cmd](Namespace(arm=ARM, smoke=None, expect_gpu=a.expect_gpu))
    return {"index": cmd_index, "gate": cmd_gate, "encode": cmd_encode, "steps": cmd_steps, "decode": cmd_decode, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
