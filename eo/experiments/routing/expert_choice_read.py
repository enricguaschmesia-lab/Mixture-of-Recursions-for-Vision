#!/usr/bin/env python
"""What expert-choice routing depends on: reads a run's saves on the 4,416 held-out single-date rows (nc layout, the rows,
orders and batches of eval_checkpoint.py's main pass). `.venv`.

  run       one save, one card: per position the depth (number of passes that took it), and the loss of the token it predicts
              topk   as trained: each pass ranks the whole sequence
              swap   the same rows with their images in another order (every image in another slot)
              cut    each pass takes what scores above a fixed number, so nothing depends on later tokens; the numbers are
                     set on training rows of the mixture's single-date stream, pass by pass, at the trained shares
              exact  the same scores ranked from the router's raw fp32 output in place of the coded rounding (an arm that
                     ranks as coded): what remains of its schedule once equal scores are told apart
            writes <out>/<tag>/step<k>_<precision>.npz and .json; rows.npz holds the tokens once
  analyse   what a table of means explains of the variation in depth, on rows the table has not seen (two halves of the rows,
            each scored with the other's table), over image positions:
              seq (slot and place, 1 of 990), place (1 of 196), type, code, type x place, and for the next token
              next_type, next_code
            place_in_type = (type x place - type) / (1 - type): of the variation left inside a type, what place explains
            P = the largest of seq, place and place_in_type; sqrt(P) is about the share of rows that follow a schedule
  selftest  planted schedules: each measure must read what was planted
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
BLOCK, PLACES, N_BLOCKS = 198, 196, 5                 # BO, 196 tokens, EO; five images a row
N_IDS = 85680


# ------------------------------------------------------------------------------------------------------------ measures
def cross_r2(depth, key, half, fallback=None):
    """1 - SSE / SST of depth predicted by its key's mean in the other half of the rows. depth, key (n,), half (n,) bool.
    Keys the other half lacks take `fallback`'s mean (another key) or the overall mean."""
    d = depth.astype(np.float64)
    sse = sst = 0.0
    n = int(key.max()) + 1
    for h in (False, True):
        tr, te = half != h, half == h
        mu = d[tr].mean()
        c = np.bincount(key[tr], minlength=n)
        m = np.bincount(key[tr], d[tr], minlength=n) / np.maximum(c, 1)
        base = np.full(te.sum(), mu)
        if fallback is not None:
            nf = int(fallback.max()) + 1
            cf = np.bincount(fallback[tr], minlength=nf)
            base = np.where(cf > 0, np.bincount(fallback[tr], d[tr], minlength=nf) / np.maximum(cf, 1), mu)[fallback[te]]
        pred = np.where(c[key[te]] > 0, m[key[te]], base)
        sse += float(((d[te] - pred) ** 2).sum())
        sst += float(((d[te] - d[te].mean()) ** 2).sum())
    return 1 - sse / sst if sst > 0 else float("nan")


def frame(ids, mids):
    """The keys of every image position, each (rows, 980); `half` splits the rows."""
    R, L = ids.shape
    assert L == BLOCK * N_BLOCKS, L
    pos = np.arange(L)
    img = (pos % BLOCK != 0) & (pos % BLOCK != BLOCK - 1)
    nxt_i, nxt_m = np.roll(ids, -1, 1), np.roll(mids, -1, 1)
    place = np.broadcast_to(pos % BLOCK - 1, (R, L))
    last = pos % BLOCK == BLOCK - 2                      # the next token is the image's end mark
    nxt_m = np.where(last, 0, nxt_m)
    half = np.broadcast_to((np.random.default_rng(0).permutation(R) % 2 == 1)[:, None], (R, L))
    k = {"seq": np.broadcast_to(pos, (R, L)), "place": place, "type": mids, "code": ids, "type_place": mids * PLACES + place, "type_seq": mids.astype(np.int64) * L + pos,
         "next_type": nxt_m, "next_code": nxt_i}
    return {n: v[:, img].reshape(-1).astype(np.int64) for n, v in k.items()}, half[:, img].reshape(-1), img


def explained(depth, K, half, img):
    d = depth[:, img].reshape(-1)
    fb = {"code": "type", "next_code": "next_type"}
    out = {k: cross_r2(d, v, half, K[fb[k]] if k in fb else None) for k, v in K.items()}
    left = 1 - out["type"]
    out["place_in_type"] = (out["type_place"] - out["type"]) / left if left > 1e-6 else 0.0
    out["seq_in_type"] = (out["type_seq"] - out["type"]) / left if left > 1e-6 else 0.0
    out["P"] = max(out["seq"], out["place"], out["place_in_type"])
    return out


def swap_test(depth, depth_s, perm, img):
    """perm (rows, blocks): block j of the swapped row is block perm[j] of the row. For tokens whose usual depth differs by
    half a pass or more between the old and the new place: the share that keeps its depth, and the share nearer the new
    place's usual depth."""
    R, L = depth.shape
    usual = depth.mean(0)
    src = (perm[:, :, None] * BLOCK + np.arange(BLOCK)[None, None]).reshape(R, L)
    d0 = np.take_along_axis(depth, src, 1).astype(float)
    told, tnew, d1 = usual[src], np.broadcast_to(usual, (R, L)), depth_s.astype(float)
    use = (np.abs(told - tnew) >= 0.5) & img[None]
    keep_all = float((d0 == d1)[:, img].mean())
    if not use.any():
        return {"tokens": 0, "kept_all_tokens": keep_all}
    return {"tokens": int(use.sum()), "share_of_image_tokens": float(use[:, img].mean()), "kept": float((d0 == d1)[use].mean()),
            "nearer_new_place": float((np.abs(d1 - tnew) < np.abs(d1 - told))[use].mean()), "kept_all_tokens": keep_all}


def describe(depth, K, img):
    d = depth[:, img].reshape(-1).astype(float)
    t = K["type"]
    thirds = [round(float(x.mean()), 4) for x in np.array_split(depth.astype(float), 3, axis=1)]
    return {"mean": float(depth.mean()), "by_type": {int(k): float(d[t == k].mean()) for k in np.unique(t)},
            "by_third_of_sequence": thirds, "by_slot": [float(depth[:, i * BLOCK:(i + 1) * BLOCK].mean()) for i in range(N_BLOCKS)],
            "shares_1_2_3": [float((d == k).mean()) for k in (1, 2, 3)],
            "delimiters": float(depth[:, ~img].mean())}


def analyse(a):
    rows = np.load(a.dir / "rows.npz")
    K, half, img = frame(rows["ids"], rows["mids"])
    res = {}
    for p in sorted(a.dir.glob("step*_*.npz"), key=lambda p: (int(p.stem.split("_")[0][4:]), p.stem)):
        z = np.load(p)
        r = {}
        for m in ("topk", "exact", "cut"):
            if f"depth_{m}" in z:
                r[m] = {"explained": explained(z[f"depth_{m}"], K, half, img), **describe(z[f"depth_{m}"], K, img)}
            if f"nll_{m}" in z:
                n = z[f"nll_{m}"]
                r.setdefault(m, {})["image_ce"] = float(np.nanmean(n.astype(np.float64)))
        if "depth_swap" in z:
            r["swap"] = swap_test(z["depth_topk"], z["depth_swap"], z["perm"], img)
        r["meta"] = json.loads(p.with_suffix(".json").read_text())
        res[p.stem] = r
        e = r.get("topk", {}).get("explained")
        if e:
            print(p.stem, {k: round(v, 3) for k, v in e.items()}, "exact P", (r.get("exact") or {}).get("explained", {}).get("P"), "swap", r.get("swap"), "ties", r["meta"].get("ties"), flush=True)
    if not res:
        raise SystemExit(f"{a.dir} holds no step*.npz")
    (a.dir / "analysis.json").write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------------------ selftest
def selftest(a):
    if a.dir:
        z = np.load(a.dir / "rows.npz")
        ids, mids = z["ids"], z["mids"]
    else:                                                # rows of the same form, types in random order
        rng = np.random.default_rng(3)
        R = 1200
        mids = np.zeros((R, BLOCK * N_BLOCKS), np.int64)
        for r in range(R):
            mids[r] = np.repeat(rng.permutation(np.array([1, 2, 4, 5, 6])), BLOCK)
        ids = mids * 1000 + rng.integers(0, 50, mids.shape)
    rng = np.random.default_rng(1)
    R, L = ids.shape
    K, half, img = frame(ids, mids)
    three = np.broadcast_to(1 + np.arange(L) * 3 // L, (R, L)).copy()
    rand = 1 + np.argsort(np.argsort(rng.random((R, L)), 1), 1) * 3 // L
    some = np.where(rng.random(R)[:, None] < 0.30, three, rand)
    some20 = np.where(rng.random(R)[:, None] < 0.20, three, rand)
    take = lambda score: 1 + np.argsort(np.argsort(score, 1), 1) * 3 // L          # noqa: E731  a third of each row at each depth
    bytype = take(np.take(np.array([0, 1, 5, 3, 2, 4, 2.5]), mids) + 0.5 * rng.random((R, L)))
    col = np.broadcast_to(np.arange(L) % BLOCK, (R, L))
    mixed = take(np.where(np.isin(mids, (1, 4, 6)), col, BLOCK - col) + 0.5 * rng.random((R, L)))
    byplace = np.broadcast_to(1 + (np.arange(L) % BLOCK).clip(1, PLACES) * 3 // BLOCK, (R, L))
    code3 = 1 + (ids * 2654435761 % 2**32) % 3
    ex = {n: explained(d, K, half, img) for n, d in dict(three=three, some=some, some20=some20, mixed=mixed, rand=rand, bytype=bytype, byplace=byplace, bycode=code3).items()}
    perm = np.stack([np.roll(np.arange(N_BLOCKS), rng.integers(1, N_BLOCKS)) for _ in range(R)])
    src = (perm[:, :, None] * BLOCK + np.arange(BLOCK)[None, None]).reshape(R, L)
    follows, sticks = swap_test(three, three, perm, img), swap_test(three, np.take_along_axis(three, src, 1), perm, img)
    checks = {
        "a three-band schedule by position reads P >= 0.99": ex["three"]["P"] >= 0.99,
        "the same on 30% of the rows reads above the limit of a no (0.04), near 0.09": 0.07 <= ex["some"]["P"] <= 0.10,
        "on 20% of the rows it reads near 0.04": 0.03 <= ex["some20"]["P"] <= 0.05,
        "a place schedule turned round in some types: seq and place read under 0.06, P >= 0.9": max(ex["mixed"]["seq"], ex["mixed"]["place"]) < 0.06 and ex["mixed"]["P"] >= 0.9,
        "random selection reads P and every table <= 0.02": max(ex["rand"].values()) <= 0.02,
        "a schedule by type, a third of each row at each depth, reads P <= 0.02 and type 0.8 to 0.9": ex["bytype"]["P"] <= 0.02 and 0.8 <= ex["bytype"]["type"] <= 0.9,
        "a schedule by place in the image reads place >= 0.99 and type <= 0.02": ex["byplace"]["place"] >= 0.99 and ex["byplace"]["type"] <= 0.02,
        "a schedule by code reads code >= 0.95 and P <= 0.02": ex["bycode"]["code"] >= 0.95 and ex["bycode"]["P"] <= 0.02,
        "swap: a schedule by position follows the new place": follows["nearer_new_place"] >= 0.99 and follows["kept"] <= 0.01,
        "swap: depth that stays with its token keeps it": sticks["kept"] >= 0.99 and sticks["nearer_new_place"] <= 0.01}
    for k, v in checks.items():
        print("PASS" if v else "FAIL", k)
    print(json.dumps({n: {k: round(v, 3) for k, v in e.items()} for n, e in ex.items()}))
    if a.out:
        Path(a.out).write_text(json.dumps({"checks": checks, "explained": ex, "swap": {"follows": follows, "sticks": sticks}, "rows": R}, indent=1))
    return 0 if all(checks.values()) else 1


# ----------------------------------------------------------------------------------------------------------------- run
def run(a):
    import torch
    import torch.nn.functional as F
    from eo.eval import teacher_forced as TF
    from eo.generate import conditional as G
    from eo.scripts.eval_forgetting import build_temporal
    from eo.train.expert_choice import layers_of
    dev = a.device
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": None}[a.precision]
    ck = Path(a.run_dir) / f"checkpoint-{a.step}"
    model, mcfg, loaded = build_temporal(a.config, str(ck), device=dev)
    _, cfg = G.build_model("eo_terramesh/arm_b10ctrxnc_vanilla", None, device="cpu")
    ds, loader = TF.eval_loader(cfg, num_workers=4)
    TF.check_layout(model, ds)
    L = layers_of(model)
    modes = [m for m in a.modes.split(",") if m]
    if not L and set(modes) != {"topk"}:
        raise SystemExit("a model without expert-choice passes is read in its own mode only: --modes topk")
    torch.manual_seed(0)

    def forward(x):
        sel = []

        def hook(_m, args, o):
            s = o.selected_tokens
            sel.append(s.squeeze(-1) if s.dtype == torch.bool else
                       torch.zeros(args[0].shape[:2], dtype=torch.bool, device=s.device).scatter_(1, s.squeeze(-1), True))
        hs = [m.register_forward_hook(hook) for m in L]
        with torch.no_grad(), torch.autocast(dev, dtype=dtype or torch.bfloat16, enabled=dtype is not None):
            lg = model(**x).logits
        for h in hs:
            h.remove()
        return lg, (torch.stack(sel).sum(0).to(torch.uint8) if sel else None)

    def nll(lg, ids, mids):
        lab, lm = ids[:, 1:], mids[:, 1:]
        ce = F.cross_entropy(lg[:, :-1].float().transpose(1, 2), lab, reduction="none")
        return torch.where(lm > 0, ce, torch.full_like(ce, float("nan")))

    if "exact" in modes and any(m.eo_rank != "as_coded" for m in L):
        raise SystemExit("--modes exact is for an arm that ranks as coded")
    meta = {"run": str(a.run_dir), "config": a.config, "step": a.step, "precision": a.precision, "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
            "loaded": str(loaded)[:300], "modes": modes, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    cuts = None
    if "cut" in modes:
        from omegaconf import open_dict
        from eo.data import thread1_mix as TM
        tc = TM.compose(a.config, a.override)
        with open_dict(tc):
            tc.wandb = False
        tds = TM.build_train(tc)
        at = np.flatnonzero(tds.schedule.codes == TM.STREAMS.index("single"))
        at = [int(i) for i in at[np.linspace(0, len(at) - 1, a.cut_batches).astype(int)]]
        mbs = [tds[i] for i in at]
        cuts = [float("-inf")]
        for m in L:
            m.eo_keep_scores = True
        share = [1.0, 2 / 3, 1 / 3]
        for p in (1, 2):
            for q, m in enumerate(L):
                m.eo_cut = cuts[q] if q < len(cuts) else float("-inf")
            got = []
            for b in mbs:
                forward({k: b[k].to(dev) for k in ("input_ids", "attention_mask", "position_ids") if k in b})
                s = L[p].eo_scores
                got.append(s[torch.isfinite(s)].float().cpu())
            s = torch.cat(got).double().numpy()
            cuts.append(float(np.quantile(s, 1 - share[p] / share[p - 1])))
        for m in L:
            m.eo_keep_scores, m.eo_cut, m.eo_scores = False, None, None
        meta["cuts"], meta["cut_rows"] = cuts, int(sum(b["input_ids"].shape[0] for b in mbs))
    out = {f"depth_{m}": [] for m in modes if L} | {f"nll_{m}": [] for m in modes if m not in ("swap", "exact")}
    ids_all, mids_all, perms, ties = [], [], [], [[0.0, 0] for _ in L]
    rng, seen, t0 = np.random.default_rng(11), 0, time.time()
    for b in loader:
        ids, mids = b["input_ids"].to(dev), b["modality_ids"].to(dev)
        x = {k: b[k].to(dev) for k in ("input_ids", "attention_mask", "position_ids") if k in b}
        if ids.shape[1] != BLOCK * N_BLOCKS or bool((b["attention_mask"] == 0).any()):
            raise SystemExit(f"rows of {ids.shape[1]} positions, expected {BLOCK * N_BLOCKS} without padding")
        ids_all.append(ids.cpu().numpy().astype(np.int32))
        mids_all.append(mids.cpu().numpy().astype(np.int8))
        if "topk" in modes:
            for m in L:
                m.eo_count_keys = []
            lg, d = forward(x)
            for p, m in enumerate(L):
                if m.eo_cut_ties is not None:
                    ties[p][0] += float(m.eo_cut_ties[0])
                    ties[p][1] += m.eo_cut_ties[1]
                m.eo_count_keys = m.eo_pass_counts = m.eo_cut_ties = None
            out["nll_topk"].append(nll(lg, ids, mids).cpu().numpy())
            if L:
                out["depth_topk"].append(d.cpu().numpy())
            del lg
        if "exact" in modes:
            for m in L:
                m.eo_rank = "fp32"
            _, d = forward(x)
            for m in L:
                m.eo_rank = "as_coded"
            out["depth_exact"].append(d.cpu().numpy())
        if "swap" in modes:
            perm = np.stack([np.roll(np.arange(N_BLOCKS), rng.integers(1, N_BLOCKS)) for _ in range(len(ids))])
            src = torch.from_numpy((perm[:, :, None] * BLOCK + np.arange(BLOCK)[None, None]).reshape(len(ids), -1)).to(dev)
            _, d = forward({**x, "input_ids": torch.gather(ids, 1, src)})
            perms.append(perm.astype(np.int8))
            out["depth_swap"].append(d.cpu().numpy())
        if "cut" in modes:
            for m, c in zip(L, cuts):
                m.eo_cut = c
            lg, d = forward(x)
            for m in L:
                m.eo_cut = None
            out["nll_cut"].append(nll(lg, ids, mids).cpu().numpy())
            out["depth_cut"].append(d.cpu().numpy())
            del lg
        seen += len(ids)
        if a.limit and seen >= a.limit:
            break
    if not a.limit and seen != len(ds):
        raise SystemExit(f"{seen} rows read of {len(ds)}")
    a.out.mkdir(parents=True, exist_ok=True)
    ids, mids = np.concatenate(ids_all), np.concatenate(mids_all)
    rp = a.out / "rows.npz"
    if rp.exists():
        z = np.load(rp)
        if not (np.array_equal(z["ids"], ids) and np.array_equal(z["mids"], mids)):
            raise SystemExit(f"{rp} holds other rows")
    else:
        np.savez_compressed(rp, ids=ids, mids=mids)
    arr = {k: np.concatenate(v) for k, v in out.items()}
    if perms:
        arr["perm"] = np.concatenate(perms)
    meta |= {"rows": seen, "seconds": round(time.time() - t0), "ties": [round(s / n, 6) if n else None for s, n in ties],
             "image_ce": {k: float(np.nanmean(v.astype(np.float64))) for k, v in arr.items() if k.startswith("nll")},
             "mean_depth": {k: float(v.mean()) for k, v in arr.items() if k.startswith("depth")}}
    p = a.out / f"step{a.step}_{a.precision}.npz"
    np.savez_compressed(p, **arr)
    p.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("step", "rows", "seconds", "image_ce", "mean_depth", "ties")} | {"cuts": cuts}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--run-dir", required=True)
    r.add_argument("--step", type=int, required=True)
    r.add_argument("--precision", choices=("fp16", "bf16", "fp32"), required=True)
    r.add_argument("--modes", default="topk,swap,cut")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--override", action="append", default=[], help="data roots for the cut's training rows")
    r.add_argument("--cut-batches", type=int, default=32)
    r.add_argument("--device", default="cuda")
    r.add_argument("--limit", type=int, default=0)
    n = sub.add_parser("analyse")
    n.add_argument("dir", type=Path)
    s = sub.add_parser("selftest")
    s.add_argument("--dir", type=Path, default=None, help="a folder with rows.npz: the real rows' layout")
    s.add_argument("--out")
    a = ap.parse_args()
    return {"run": run, "analyse": analyse, "selftest": selftest}[a.cmd](a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
