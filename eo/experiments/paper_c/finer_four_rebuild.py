#!/usr/bin/env python
"""Paper C, C16.TOF, check C0: do finer tokens rebuild the pictures of PASTIS better than normal ones? (CloudSen12 beside.) `mor` env, CPU.

The rule stands in docs/plans/paper_c_c16_scaling.md, "C16.TOF". A picture's native pixels (validation, turn 0) are encoded as TO's normal tokens were (one bilinear
enlargement to 224) and as four quarters, each enlarged to 224 alone; both are decoded (10 steps, clamp off), brought back to the native grid by averaging, and compared with
the true ten bands in the tokenizer's units.
    run  --task pastis|cloudsen12 --n N      resumable per picture
    more --task pastis|cloudsen12            the same normal codes decoded with three more noises: the finer side averages four times as many decoded pixels, so the normal side
                                             must too (c-consistency's review, before any error was opened)
    read                                     the ratio finer / normal with its interval over pictures, and its control
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "eo"), str(REPO / "eo/experiments/tokenizer_contract")]
PACK = Path("/data/enric/data/tmft4/pack")
OUT = Path("/data/enric/reports/paper_c/thread1/tm_shared/tmft4_fine/rebuild")
SIDE = {"pastis": 128, "cloudsen12": 224}
N = {"pastis": 24, "cloudsen12": 16}
STEPS = 10


def picks(task: str) -> list:
    x = np.load(PACK / f"{task}_val_x.npy", mmap_mode="r")
    r = np.random.default_rng(0)
    i = r.choice(len(x), N[task], replace=False)
    if task == "pastis":
        return [(int(a), j % 7, 0, 0) for j, a in enumerate(i)]
    from eo.maps import tiling
    cut = [(y, x0) for y, x0, _ in tiling.plan("cloudsen12", 512)]
    return [(int(a), 0, *cut[j % 9]) for j, a in enumerate(i)]


def physical(task: str, p):
    """(1, 12, side, side) DN in the tokenizer's band order, native grid."""
    import torch
    from eo.geobench import s2 as G
    x = np.load(PACK / f"{task}_val_x.npy", mmap_mode="r")
    if task == "pastis":
        return G.assemble_pastis(torch.from_numpy(np.array(x[p[0], p[1]])[None].astype(np.float32)), G.CHOSEN_IMPUTATION)
    a = np.moveaxis(np.array(x[p[0], p[2]:p[2] + 224, p[3]:p[3] + 224]), -1, 0)[None].astype(np.float32)
    return G.fill_nodata(torch.from_numpy(a))[0]


def quarters(x):
    h = x.shape[-1] // 2
    return [x[..., h * a:h * a + h, h * b:h * b + h] for a in (0, 1) for b in (0, 1)]


def back(z, side: int):
    """224 pixels back to the native grid: each native pixel is the mean of what it covers (exact for any ratio)."""
    import torch
    n = z.shape[-1]
    e = torch.linspace(0, n, side + 1, dtype=torch.float64)
    i = torch.arange(n, dtype=torch.float64)
    w = (torch.minimum(e[1:, None], i[None] + 1) - torch.maximum(e[:-1, None], i[None])).clamp(min=0)
    w = (w / w.sum(1, keepdim=True)).to(z.dtype)
    return torch.einsum("ai,bcij,dj->bcad", w, z, w)


def join(q):
    import torch
    return torch.cat([torch.cat(q[:2], -1), torch.cat(q[2:], -1)], -2)


def cmd_run(a) -> int:
    import torch
    import clamp_test as CT
    from eo.geobench import s2 as G
    from terramesh_tok import preprocess as P, tokenizers as T
    if a.threads:
        torch.set_num_threads(a.threads)
    tok = T.build("S2L2A", "cpu")
    torch.set_float32_matmul_precision("highest")
    sched = CT.scheduler_like(tok, **CT.VARIANTS["noclip"])
    s, h = SIDE[a.task], SIDE[a.task] // 2
    (OUT / a.task).mkdir(parents=True, exist_ok=True)
    for j, p in enumerate(picks(a.task)[:a.n]):
        f = OUT / a.task / f"{j:03d}.npz"
        if f.exists():
            continue
        t0 = time.time()
        x = physical(a.task, p)
        big = [G.resample(x), *(G.resample(q) for q in quarters(x))]
        with torch.no_grad():
            c = [P.flatten_tokens(T.encode(tok, G.standardize(b))).long().view(1, 14, 14) for b in big]
            o = []
            for i, q in enumerate(c):
                torch.manual_seed(10 * j + i)
                o.append(tok.decode_tokens(q, timesteps=STEPS, scheduler=sched).float())
        z = G.standardize(x)
        r = {"true": z, "normal": back(o[0], s), "finer": join([back(q, h) for q in o[1:]]), "grid_normal": back(G.standardize(big[0]), s),
             "grid_finer": join([back(G.standardize(q), h) for q in big[1:]])}
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, pick=np.asarray(p), codes=torch.cat(c).numpy().astype(np.uint16), **{k: v[0].numpy().astype(np.float32) for k, v in r.items()})
        os.replace(tmp, f)
        print(f"{a.task} {j + 1}/{a.n}: {time.time() - t0:.0f} s", flush=True)
    return 0


def cmd_more(a) -> int:
    import torch
    import clamp_test as CT
    from terramesh_tok import tokenizers as T
    if a.threads:
        torch.set_num_threads(a.threads)
    tok = T.build("S2L2A", "cpu")
    torch.set_float32_matmul_precision("highest")
    sched = CT.scheduler_like(tok, **CT.VARIANTS["noclip"])
    for f in sorted((OUT / a.task).glob("[0-9][0-9][0-9].npz")):
        g, t0 = f.with_name(f"more_{f.name}"), time.time()
        if g.exists():
            continue
        c, o = torch.from_numpy(np.load(f)["codes"][:1].astype(np.int64)).view(1, 14, 14), []
        with torch.no_grad():
            for i in range(3):
                torch.manual_seed(100000 + 10 * int(f.stem) + i)
                o.append(back(tok.decode_tokens(c, timesteps=STEPS, scheduler=sched).float(), SIDE[a.task])[0].numpy())
        tmp = g.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, normal=np.stack(o).astype(np.float32))
        os.replace(tmp, g)
        print(f"{a.task} more {f.stem}: {time.time() - t0:.0f} s", flush=True)
    return 0


def detail(e: np.ndarray, side: int) -> np.ndarray:
    """The error without each normal token's own mean (14 x 14 places, pixels given to the place that holds their centre)."""
    g = ((np.arange(side) + 0.5) * 14 / side).astype(int)
    c = (g[:, None] * 14 + g[None]).ravel()
    q = e.reshape(len(e), -1)
    n = np.bincount(c, minlength=196)
    return (q - np.stack([np.bincount(c, w, minlength=196) / n for w in q])[:, c]).reshape(e.shape)


def cmd_read(a) -> int:
    from eo.geobench import s2 as G
    ten = [list(G.ORDER).index(b) for b in G.PASTIS_BANDS]
    res = {"when": time.strftime("%F %T")}
    for t in ("pastis", "cloudsen12"):
        z = [np.load(f) for f in sorted((OUT / t).glob("[0-9]*[0-9].npz"))]
        w = [np.load(f)["normal"] for f in sorted((OUT / t).glob("more_*[0-9].npz"))]
        if len(z) != N[t] or len(w) != N[t]:
            print(f"{t}: {len(z)} and {len(w)} of {N[t]} pictures")
            continue
        true, s = np.stack([q["true"][ten] for q in z]).astype(np.float64), SIDE[t]
        E = {k: np.stack([q[k][ten] for q in z]) - true for k in ("normal", "finer", "grid_normal", "grid_finer")}
        E["normal, four noises"] = np.stack([(q["normal"][ten] + v[:, ten].sum(0)) / 4 for q, v in zip(z, w)]) - true
        E["another picture's finer"] = np.stack([z[(i + 1) % len(z)]["finer"][ten] for i in range(len(z))]) - true
        sq = {k: (v ** 2).mean((1, 2, 3)) for k, v in E.items()}
        dt = {k: np.array([(detail(e, s) ** 2).mean() for e in v]) for k, v in E.items()}
        own = np.array([(detail(e, s) ** 2).mean() for e in true])
        ix = np.random.default_rng(0).integers(0, len(z), (10000, len(z)))

        def ratio(p, q):
            return [float(p.sum() / q.sum()), *(float(x) for x in np.percentile(p[ix].sum(1) / q[ix].sum(1), [2.5, 97.5]))]
        r = {"pictures": len(z), "mean squared error": {k: float(v.mean()) for k, v in sq.items()}, "finer / normal": ratio(sq["finer"], sq["normal"]), "finer / normal, four noises": ratio(sq["finer"], sq["normal, four noises"]),
             "detail": {k: float(v.mean()) for k, v in dt.items()}, "detail of the picture itself": float(own.mean()), "detail, finer / normal": ratio(dt["finer"], dt["normal"]), "detail, finer / normal, four noises": ratio(dt["finer"], dt["normal, four noises"]),
             "pictures where finer is better": int((sq["finer"] < sq["normal, four noises"]).sum()), "control: another picture's finer / normal": ratio(sq["another picture's finer"], sq["normal"])}
        r["control_ok"] = r["control: another picture's finer / normal"][1] > 1
        r["stays_in"] = bool(r["control_ok"] and r["finer / normal"][2] < 1 and r["finer / normal, four noises"][2] < 1)
        res[t] = r
    (OUT / "read.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("cmd", choices=("run", "more", "read"))
    q.add_argument("--task", choices=tuple(SIDE))
    q.add_argument("--n", type=int, default=99)
    q.add_argument("--threads", type=int, default=0)
    a = q.parse_args()
    raise SystemExit({"run": cmd_run, "more": cmd_more, "read": cmd_read}[a.cmd](a))
