#!/usr/bin/env python
"""Does TerraMind's S2L2A tokenizer lose more detail on built-up land than on other land, at equal contrast? And how much could
another choice of the same codes win back? (`mor` env)

    prep                         CPU  TerraMesh val: per corpus 500 images at random and 500 of those >= 25% built-up
    decode --seed 0|1            GPU  the stored (cleaned) tokens, 10 steps, clamp off, batch 32; resumable per batch
    search                       GPU  64 MM-5B training crops: coordinate search over the codes, codebook and decoder frozen
    speed                        GPU  seconds per image of the tokenizer's own training forward + backward; no weight changes
    score                        CPU  per-patch errors, classes compared within cells of equal contrast and fineness

Unit: one token's 16 x 16 px patch, >= 75% one LULC class, no cloud or no-data pixel. Ten bands, the tokenizer's z units.
contrast = variance within the patch, mean over bands; fine = share of it left after removing 4 x 4 px means; detail error =
MSE after removing each band's patch mean. Interval: bootstrap over locations (ssl4eos12) or grid cells (majortom).
"""
import argparse
import json
import sys
import tarfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "eo"), str(Path(__file__).resolve().parent)]
import consistency_step6_pix as PX  # noqa: E402  (decode_batch, tokenizer, ten_index, crops: 6.12's own)
from terramesh_tok import clean as CL, contract as C, io as tio, preprocess as PP  # noqa: E402

VAL = Path(tio.ROOT)
OUT = Path("/data/enric/reports/paper_c/s2_tokenizer")
CORPORA = ("majortom", "ssl4eos12")
BUILT, OTHERS = 5, (2, 4, 6, 9)                      # trees, crops, bare ground, rangeland
MM_URBAN = (9, 10, 11, 12, 14, 15, 16, 17)           # MM-5B L3's man-made classes but park/square
N, BATCH = 500, 32


def _lulc(shard):
    return [(s, np.bincount(PP.center_crop(a[0]).reshape(-1), minlength=10)) for s, a in tio.iter_shard("LULC", shard)]


def _read(job):
    shard, stems = job
    out = {}
    for mod in ("S2L2A", "LULC"):
        with tarfile.open(VAL / mod / shard) as tf:
            for m in tf:
                s = m.name[:-len(".zarr.zip")]
                if s in stems:
                    out.setdefault(s, {})[mod] = PP.center_crop(tio._decode_zarr_zip(tf.extractfile(m).read())[0]).copy()
    return out


def cmd_prep(a):
    import pandas as pd
    t0 = time.time()
    idx = pd.read_parquet(VAL / "tok_index.parquet")
    sh = sorted(idx.source_shard.unique())             # shuffled shards: every fifth majortom one, for the disk
    want = [x for x in sh if x.startswith("ssl")] + [x for x in sh if x.startswith("major")][::5]
    idx = idx[idx.source_shard.isin(want)].reset_index(drop=True)
    with Pool(2) as p:
        h = dict(x for l in p.imap_unordered(_lulc, sorted(want), chunksize=1) for x in l)
    cnt = np.stack([h[s] for s in idx.stem])
    ok = 224 * 224 - cnt[:, 0] - cnt[:, 8]
    idx["built"] = np.where(ok > 0, cnt[:, 5] / np.maximum(ok, 1), 0)
    md = pd.read_parquet(VAL.parent / "val_metadata.parquet")
    idx["sid"] = idx.stem.map(dict(zip(md.zarr.str.replace(".zarr.zip", "", regex=False), md.sample_id)))
    assert idx.sid.notna().all()
    idx["block"] = np.where(idx.corpus.str.startswith("ssl"), idx.sid.str.rsplit("_", n=1).str[0], idx.sid.str.rsplit("_", n=2).str[0])
    rng, pick = np.random.default_rng(0), []
    for corpus in CORPORA:
        g = idx[(idx.corpus == corpus) & (ok >= 224 * 112)]
        r = rng.choice(g.index, N, replace=False)
        u = g[(g.built >= 0.25) & ~g.index.isin(r)].index
        print(corpus, len(g), "images,", len(u), "of the rest are >= 25% built-up", flush=True)
        b = rng.choice(u, min(N, len(u)), replace=False)
        pick += [idx.loc[r].assign(arm="random"), idx.loc[b].assign(arm="built")]
    sel = pd.concat(pick).sample(frac=1, random_state=0).reset_index(drop=True)
    print(f"picked ({time.time() - t0:.0f} s)", flush=True)
    off = CL.load_labels(CL.clean_root(VAL)).set_index("row").offset
    mean, std = (np.array(x["S2L2A"], np.float32)[PX.ten_index(), None, None] for x in (C.V1_TOK_MEAN, C.V1_TOK_STD))
    X = np.lib.format.open_memmap(OUT / "val_x.npy", mode="w+", dtype=np.float16, shape=(len(sel), 10, 224, 224))
    L, seen = np.zeros((len(sel), 224, 224), np.uint8), 0
    for sh, g in sel.groupby("source_shard"):          # one shard at a time, written before the next: little memory
        got = _read((sh, set(g.stem)))
        for i, s, r in zip(g.index, g.stem, g.row):
            X[i] = (CL.correct_s2(got[s]["S2L2A"], bool(off[r]))[PX.ten_index()].astype(np.float32) - mean) / std
            L[i], seen = got[s]["LULC"].reshape(224, 224), seen + 1
        X.flush()
        print(sh, len(g), f"{time.time() - t0:.0f} s", flush=True)
    assert seen == len(sel)
    np.save(OUT / "val_lulc.npy", L)
    tok = np.load(CL.clean_root(VAL) / C.tok_dir_name("S2L2A") / "tokens.npy", mmap_mode="r")
    np.save(OUT / "val_tok.npy", np.stack([tok[r] for r in sel.row]))
    sel.to_parquet(OUT / "val_sel.parquet")
    print(sel.groupby(["corpus", "arm"]).size().to_dict(), "finite", float(np.isfinite(X[::20]).mean()), f"{time.time() - t0:.0f} s")


def cmd_decode(a):
    PX.card(a.expect_gpu)
    codes, d = np.load(OUT / "val_tok.npy"), OUT / f"dec_s{a.seed}"
    d.mkdir(exist_ok=True)
    tok, sched = PX.tokenizer()
    t0 = time.time()
    for b in range(-(-len(codes) // BATCH)):
        f = d / f"{b:04d}.npy"
        if f.exists():
            continue
        x = PX.decode_batch(tok, sched, codes[b * BATCH:(b + 1) * BATCH], 10000 * a.seed + b, 10)
        np.save(d / "tmp.npy", x)
        (d / "tmp.npy").rename(f)
        if b % 20 == 0:
            print(b, f"{time.time() - t0:.0f} s", flush=True)
    (d / "DONE").write_text(PX.now())


# ------------------------------------------------------------------------------------------- the search over codes
def cmd_search(a):
    import torch
    PX.card(a.expect_gpu)
    st = json.loads((OUT.parent / "consistency/step6/pix/steps.json").read_text())
    rows = np.array(st["rows"])
    _, c = PX.crops()
    ref = np.load(PX.CACHE / "P.npy", mmap_mode="r")[rows].astype(np.float32)
    start = np.asarray(np.load(PX.TOK / "S2L2A_tok224" / "tokens.npy", mmap_mode="r")[c.view.values[rows]]).astype(np.int64).reshape(-1, 14, 14)
    tok, sched = PX.tokenizer()
    ten = PX.ten_index()
    lev, bas = tok.quantize._levels.cuda().long(), tok.quantize._basis.cuda().long()
    X = torch.from_numpy(ref).cuda()
    gen = torch.Generator("cuda").manual_seed(0)
    T = tok.num_train_timesteps - 1

    def first(cd, noise):                              # (B,14,14) error of the decoder's one-step image, per patch
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            o = tok.decoder(noise, torch.tensor(T, device="cuda"), tok.tokens_to_embedding(cd), cond_mask=None, orig_res=None)
        return o.float()[:, ten]

    def patch(e2):
        return torch.nn.functional.avg_pool2d(e2.mean(1, keepdim=True), 16)[:, 0]

    def around(p):                                     # mean over the 3 x 3 patches around each patch
        return torch.nn.functional.avg_pool2d(p[:, None], 3, 1, 1, count_include_pad=False)[:, 0]

    def full(cd):                                      # 6.12's own error: 10 steps, seeds 0 and 1
        d = np.concatenate([PX.decode_batch(tok, sched, cd[i:i + BATCH].reshape(-1, 196), i // BATCH, 10) for i in (0, BATCH)]).astype(np.float32)
        return np.sqrt(((d - ref) ** 2).mean((1, 2, 3)))

    noise = torch.randn((BATCH, 12, 224, 224), generator=gen, device="cuda")
    best = torch.from_numpy(start).cuda()
    e0, eshuf = full(start), full(np.roll(start, 1, 0))
    hist, t0 = [], time.time()
    one = lambda cd: torch.cat([patch((first(cd[i:i + BATCH], noise) - X[i:i + BATCH]) ** 2) for i in (0, BATCH)])
    hist.append(float(one(best).mean().sqrt()))
    print(f"start: 10-step {e0.mean():.4f}, another crop's codes {eshuf.mean():.4f}; one-step {hist[0]:.4f}", flush=True)
    for sweep in range(a.sweeps):
        changed = 0
        for col in range(16):
            m = torch.zeros((14, 14), dtype=torch.bool, device="cuda")
            m[col // 4::4, col % 4::4] = True
            cur = around(one(best))
            cand_best, code_best = cur.clone(), best.clone()
            for k in range(16):
                if k < 10:                             # one level up or down on one of the five digits
                    dg = (best // bas[k // 2]) % lev[k // 2]
                    nd = (dg + (1 if k % 2 else -1)).clamp(min=0).minimum(lev[k // 2] - 1)
                    new = best + (nd - dg) * bas[k // 2]
                else:                                  # a code used elsewhere in the 64 crops
                    new = best.flatten()[torch.randint(best.numel(), best.shape, generator=gen, device="cuda")]
                e = around(one(torch.where(m, new, best)))
                up = m & (e < cand_best)
                cand_best, code_best = torch.where(up, e, cand_best), torch.where(up, new, code_best)
            changed += int((code_best != best).sum())
            best = code_best
        hist.append(float(one(best).mean().sqrt()))
        e1 = full(best.cpu().numpy())
        print(f"sweep {sweep + 1}: {changed} of 12544 codes changed; one-step {hist[-1]:.4f}; 10-step {e1.mean():.4f}; {time.time() - t0:.0f} s", flush=True)
        r = {"when": PX.now(), "start": float(e0.mean()), "another_crops_codes": float(eshuf.mean()), "one_step": hist, "end": float(e1.mean()),
             "per_crop_drop_ci": np.percentile([(e0 - e1)[np.random.default_rng(i).integers(0, 64, 64)].mean() for i in range(2000)], [2.5, 97.5]).tolist(),
             "codes_kept": float((best.cpu().numpy() == start).mean()), "sweeps": sweep + 1, "seconds": time.time() - t0, "last_sweep_changed": changed}
        (OUT / "search.json").write_text(json.dumps(r, indent=1))
    np.save(OUT / "search_codes.npy", best.cpu().numpy())


def cmd_speed(a):
    import torch
    name = PX.card(a.expect_gpu)
    tok, _ = PX.tokenizer()
    x = torch.randn((a.bs, 12, 224, 224), device="cuda")
    rep = {"when": PX.now(), "gpu": name, "batch": a.bs, "precision": "fp16 autocast", "weights_updated": False}
    for mode in ("all", "decoder only", "encoder only"):
        for n, p in tok.named_parameters():
            p.requires_grad_(mode == "all" or n.startswith("decoder.") == (mode == "decoder only"))
        torch.cuda.reset_peak_memory_stats()
        ts = []
        for i in range(12):
            torch.cuda.synchronize(); t = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                o, _ = tok.train_forward(x, torch.randn_like(x), torch.randint(0, 1000, (a.bs,), device="cuda"))
            ((o.float() - x) ** 2).mean().backward()
            tok.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); ts.append(time.time() - t)
        rep[mode] = {"ms_per_image": 1000 * float(np.median(ts[3:])) / a.bs, "peak_GiB": torch.cuda.max_memory_allocated() / 2 ** 30}
        print(mode, rep[mode], flush=True)
    (OUT / f"speed_{name.split()[-1]}.json").write_text(json.dumps(rep, indent=1))


# ------------------------------------------------------------------------------------------------------- the score
def _patches(x):                                       # (n, 10, 224, 224) -> (n, 196, 10, 16, 16)
    n = len(x)
    return x.reshape(n, 10, 14, 16, 14, 16).transpose(0, 2, 4, 1, 3, 5).reshape(n, 196, 10, 16, 16)


def measure(ref, decs):
    """(n, 196) arrays: contrast, fine share, detail error (mean over decodings)."""
    p = _patches(ref.astype(np.float32))
    q = p - p.mean((-1, -2), keepdims=True)
    con = (q ** 2).mean((-1, -2, -3))
    m4 = q.reshape(*q.shape[:3], 4, 4, 4, 4).mean((-1, -3))
    fine = 1 - (m4 ** 2).mean((-1, -2, -3)) / np.maximum(con, 1e-9)
    e = []
    for d in decs:
        g = _patches(d.astype(np.float32)) - p
        e.append(((g - g.mean((-1, -2), keepdims=True)) ** 2).mean((-1, -2, -3)))
    return con, fine, np.mean(e, 0)


def purity(lab, n_cls, bad):
    """(n, 196) the class filling >= 75% of a patch that holds no `bad` pixel, else -1."""
    p = lab.reshape(-1, 14, 16, 14, 16).transpose(0, 1, 3, 2, 4).reshape(-1, 256)
    cnt = np.stack([(p == k).sum(1) for k in range(n_cls)], 1)
    ok = (cnt.max(1) >= 192) & (cnt[:, list(bad)].sum(1) == 0)
    return np.where(ok, cnt.argmax(1), -1).reshape(-1, 196)


def _score_val(rng_):
    lo, hi = rng_
    x = np.load(OUT / "val_x.npy", mmap_mode="r")
    dec = [np.concatenate([np.load(OUT / f"dec_s{s}" / f"{b:04d}.npy") for b in range(lo // BATCH, -(-hi // BATCH))]) for s in (0, 1)]
    r = np.asarray(x[lo:hi])
    return measure(r, dec) + (measure(r, dec[:1])[2], measure(np.roll(r, 1, 0), dec[:1])[2])


def _score_mm(rows):
    return measure(np.asarray(np.load(PX.CACHE / "P.npy", mmap_mode="r")[rows]), [np.asarray(np.load(PX.CACHE / "T.npy", mmap_mode="r")[rows])])


def ratio(A, B, edges, wA=None, wB=None):
    """Error of A over B's at A's own mix of cells (contrast x fineness). A, B: (cell, err). -> ratio, share of A covered."""
    n = edges
    ca, cb = np.bincount(A[0], wA, n), np.bincount(B[0], wB, n)
    sa = np.bincount(A[0], A[1] if wA is None else A[1] * wA, n)
    sb = np.bincount(B[0], B[1] if wB is None else B[1] * wB, n)
    ok = (cb >= 20) & (ca > 0)
    return (sa[ok].sum() / (ca[ok] * (sb[ok] / cb[ok])).sum(), ca[ok].sum() / ca.sum()) if ok.any() else (np.nan, 0.0)


def boot(A, B, blA, blB, n, rng, reps=400):
    """Blocks of A and B resampled jointly by location: (cell, err) with a weight per patch."""
    u, inv = np.unique(np.concatenate([blA, blB]), return_inverse=True)
    ia, ib = inv[:len(blA)], inv[len(blA):]
    out = []
    for _ in range(reps):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)).astype(float)
        out.append(ratio(A, B, n, w[ia], w[ib])[0])
    return np.nanpercentile(out, [2.5, 97.5]).tolist()


def cmd_score(a):
    import pandas as pd
    t0, rng = time.time(), np.random.default_rng(0)
    sel = pd.read_parquet(OUT / "val_sel.parquet")
    step = BATCH * 2
    f = OUT / "val_patches.npy"                        # cached: delete it if the images or decodings change
    if not f.exists():
        with Pool(3) as p:
            np.save(f, np.stack([np.concatenate(z) for z in zip(*p.map(_score_val, [(i, min(i + step, len(sel))) for i in range(0, len(sel), step)], chunksize=1))]))
    con, fine, err, err1, wrong = np.load(f)
    print(f"patches measured ({time.time() - t0:.0f} s)", flush=True)
    cls = purity(np.load(OUT / "val_lulc.npy"), 10, (0, 8))
    good = np.isfinite(err) & (con > 0)
    cls = np.where(good, cls, -1)
    b = cls == BUILT
    ce = np.quantile(con[b], np.linspace(0, 1, 13))[1:-1]
    fe = np.quantile(fine[b], np.linspace(0, 1, 6))[1:-1]
    cell = lambda c, f: np.digitize(c, ce) * 5 + np.digitize(f, fe)
    nc = 60
    K = cell(con, fine)
    blk = np.repeat(np.asarray(sel.block, dtype=str)[:, None], 196, 1)
    corp = np.repeat(np.asarray(sel.corpus, dtype=str)[:, None], 196, 1)
    names = {2: "trees", 4: "crops", 6: "bare ground", 9: "rangeland"}
    rep = {"when": PX.now(), "images": sel.groupby(["corpus", "arm"]).size().rename(str).reset_index().values.tolist(), "corpora": {}}
    cmp_ = lambda ma, mb, e=err: dict(zip(("ratio", "covered"), map(float, ratio((K[ma], e[ma]), (K[mb], e[mb]), nc))),
                                      ci=boot((K[ma], e[ma]), (K[mb], e[mb]), blk[ma], blk[mb], nc, rng), n=[int(ma.sum()), int(mb.sum())])
    for corpus in CORPORA:
        m = corp == corpus
        oth = m & np.isin(cls, OTHERS)
        r = {"raw": {n: {"patches": int((m & (cls == k)).sum()), "contrast": float(con[m & (cls == k)].mean()), "fine_share": float(fine[m & (cls == k)].mean()),
                         "detail_error": float(err[m & (cls == k)].mean()), "error_over_contrast": float(err[m & (cls == k)].sum() / con[m & (cls == k)].sum())}
                     for k, n in {BUILT: "built-up", **names}.items() if (m & (cls == k)).any()}}
        r["built over the others"] = cmp_(m & b, oth)
        r["built over each"] = {n: cmp_(m & b, m & (cls == k)) for k, n in names.items() if (m & (cls == k)).sum() > 200}
        half = np.isin(blk, rng.permutation(np.unique(blk[m]))[::2])
        r["control: others, half over half"] = cmp_(oth & half, oth & ~half)
        r["control: 15% planted on built"] = cmp_(m & b, oth, np.where(b, 1.15 * err, err))["ratio"] / r["built over the others"]["ratio"]
        sh = cls.copy(); i = np.flatnonzero((m & (b | oth)).ravel()); sh.ravel()[i] = sh.ravel()[rng.permutation(i)]
        r["control: shuffled classes"] = cmp_(m & (sh == BUILT), m & np.isin(sh, OTHERS))
        r["control: another image's rebuild over its own"] = float(wrong[m & good].mean() / err1[m & good].mean())
        rep["corpora"][corpus] = r
        print(corpus, f"{time.time() - t0:.0f} s", flush=True)
    # MM-5B's training crops, one decoding, against TerraMesh's built-up patches with one decoding too
    _, c = PX.crops()
    rows = np.sort(np.random.default_rng(1).choice(c.row[c.split == "train"].values, 1536, replace=False))
    f = OUT / "mm_patches.npy"
    if not f.exists():
        with Pool(3) as p:
            np.save(f, np.stack([np.concatenate(z) for z in zip(*p.map(_score_mm, np.array_split(rows, 24), chunksize=1))]))
    mc, mf, me = np.load(f)
    print(f"MM-5B measured ({time.time() - t0:.0f} s)", flush=True)
    ds = PX.e6_dataset("train")
    lab = np.stack([ds.view_label(v) for v in c.view.values[rows]])
    urb = np.isin(lab, MM_URBAN).astype(np.uint8) + (lab == 0) * 2
    mu = purity(urb, 3, (2,)) == 1
    mK, mbl = cell(mc, mf), np.repeat(np.asarray(c.scene, dtype=str)[rows][:, None], 196, 1)
    A, B = (mK[mu], me[mu]), (K[b], err1[b])
    q, cov = ratio(A, B, nc)
    rep["MM-5B's man-made patches over TerraMesh's built-up"] = {
        "ratio": float(q), "covered": float(cov), "ci": boot(A, B, np.char.add("mm", mbl[mu]), blk[b], nc, rng), "n": [int(mu.sum()), int(b.sum())],
        "contrast": [float(mc[mu].mean()), float(con[b].mean())], "fine_share": [float(mf[mu].mean()), float(fine[b].mean())],
        "error_over_contrast": [float(me[mu].sum() / mc[mu].sum()), float(err1[b].sum() / con[b].sum())]}
    (OUT / "recon.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prep", "decode", "search", "speed", "score"))
    ap.add_argument("--expect-gpu", default="TITAN V")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweeps", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)
