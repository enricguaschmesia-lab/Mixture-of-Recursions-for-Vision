#!/usr/bin/env python
"""Paper C, C16.TOF: the finer S2 tokens of CloudSen12's cuts and PASTIS's series, for terramind_four_ours_finer.py. `mor` env (mor-tok on lts4).

A view is what TO reads: cut, then turned (terramind_four.Data.item). Its native pixels are cut into quarters; each is enlarged to 224 pixels in one bilinear step and encoded alone by the
released S2L2A tokenizer, 32 at a time, as on MM-5B (consistency_step6_root2x.py). The four 14 x 14 grids are joined into one of 28 x 28, in raster order.
    encode --task T --split train|val [--tiny] --expect-gpu CARD|none       resumable; writes FINE/T_S/{views,tokens}.npy and metadata.json
Train views: every view that a plan of seeds 42 to 44 draws. Val views: every sample at turn 0 (CloudSen12: its nine cuts). --tiny: the few views of the 4-update runs, for the CPU checks.
FIRST, on every start: 64 views' normal tokens, 8 a turn on train, are made again from the same pixels and must equal the stored tokens TO read (99.9% on a card, 98% on a CPU; control: another
view's under 5%). Nothing is written otherwise. Test files cannot be opened (terramind_four's guard).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np                                                            # noqa: E402
import terramind_four_tok as K                                                # noqa: E402

F = K.F
FINE = Path(os.environ.get("TOF_FINE", "/data/enric/data/tmft4/fine"))
TASKS, SIDE = ("cloudsen12", "pastis"), {"cloudsen12": 224, "pastis": 128}
FRAMES = {"cloudsen12": 1, "pastis": 7}
QUARTERS = 4096                                                               # quarters a file
ME = F.sha(__file__)


def native(t: str, x):
    """(n, ...) stored views -> (n * dates, 12, side, side) in the tokenizer's units before standardization, on the native grid."""
    from eo.geobench import s2 as G
    x = x.flatten(0, 1).float() if t == "pastis" else x.float()
    return G.assemble_pastis(x, G.CHOSEN_IMPUTATION) if t == "pastis" else G.fill_nodata(x)[0]


def quarters(x):
    """(m, c, s, s) -> (4 m, c, s/2, s/2): upper left, upper right, lower left, lower right of each picture."""
    import torch
    h = x.shape[-1] // 2
    return torch.stack([x[..., a * h:a * h + h, b * h:b * h + h] for a in (0, 1) for b in (0, 1)], 1).flatten(0, 1)


def join(z: np.ndarray) -> np.ndarray:
    """(4 m, 196) tokens of the quarters -> (m, 784), the 28 x 28 grid in raster order."""
    z = np.asarray(z).reshape(-1, 2, 2, 14, 14)
    return z.transpose(0, 1, 3, 2, 4).reshape(len(z), 784)


def wanted(t: str, split: str, D, tiny: bool = False) -> np.ndarray:
    """(n, 5): view, row, turn, y0, x0, by view."""
    if split == "train":
        e = np.concatenate([F.Examples(s).p[t] if not tiny else np.concatenate([F.Examples(s).at(t, u)[:2] for u in range(4)]) for s in F.SEEDS])
        v = e[:, [F.COLS.index(c) for c in ("view", "row", "k", "y0", "x0")]]
    else:
        from eo.maps import tiling
        cut = [(y, x) for y, x, _ in tiling.plan("cloudsen12", 512)] if t == "cloudsen12" else [(0, 0)]
        rows = D.rows[t] if not tiny else np.concatenate([D.rows[t][:2], np.roll(D.rows[t], len(D.rows[t]) // 2)[:2]])      # and the two whose tokens the exchange shows
        v = np.array([(D.view(t, int(r), 0, y, x), int(r), 0, y, x) for r in rows for y, x in cut])
    v = v[np.unique(v[:, 0], return_index=True)[1]].astype(np.int64)
    bad = [q for q in v[:: max(1, len(v) // 500)] if D.view(t, *q[1:]) != q[0]]
    if bad:
        raise SystemExit(f"{t} {split}: the plan's view is not the stored one: {bad[:3]}")
    return v


def main() -> int:
    q = argparse.ArgumentParser()
    q.add_argument("cmd", choices=("encode",))
    q.add_argument("--task", choices=TASKS, required=True)
    q.add_argument("--split", choices=("train", "val"), required=True)
    q.add_argument("--tiny", action="store_true")
    q.add_argument("--expect-gpu", required=True)
    a = q.parse_args()
    import torch
    from eo.geobench import s2 as G
    from terramesh_tok import tokenizers as T
    sys.path.insert(0, str(F.REPO / "eo" / "scripts"))
    from tokenize_geobench import BATCH, encode_fixed
    assert BATCH == 32
    t, dev = a.task, "cpu" if a.expect_gpu == "none" else "cuda"
    gpu = "cpu" if dev == "cpu" else F.card(a.expect_gpu)
    if dev == "cpu" and not a.tiny:
        raise SystemExit("the whole set needs a card")
    out = FINE / f"{t}_{a.split}"
    if (out / "metadata.json").exists():
        print("encoded already")
        return 0
    (out / "parts").mkdir(parents=True, exist_ok=True)
    D, pix = K.TokData(a.split, (t,)), K.Data0(a.split, (t,))
    W = wanted(t, a.split, D, a.tiny)
    tok = T.build("S2L2A", dev)
    torch.set_float32_matmul_precision("highest")                             # importing terratorch lowers it
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False

    def enc(x) -> np.ndarray:
        assert torch.get_float32_matmul_precision() == "highest"
        with torch.no_grad():
            z = encode_fixed(tok, G.standardize(G.resample(x)))
        if z.shape != (len(x), 196) or z.min() < 0 or z.max() >= 15360:
            raise SystemExit("codes outside the tokenizer's range")
        return z.astype(np.uint16)
    # the same pixels give the tokens TO read
    n = 8 if a.tiny else 64
    r = np.random.default_rng(27)
    turns = np.unique(W[:, 2])
    pick = np.concatenate([r.choice(np.flatnonzero(W[:, 2] == k), min(n // len(turns) or 1, int((W[:, 2] == k).sum())), replace=False) for k in turns])
    x = native(t, torch.from_numpy(np.stack([pix.item(t, *W[i, 1:])[0] for i in pick]).astype(np.int32)).to(dev))
    have, want = enc(x).reshape(len(pick), -1), np.stack([D.tokens(t, int(W[i, 0])).reshape(-1) for i in pick])
    first = {"views": len(pick), "turns": turns.tolist(), "equal": float((have == want).mean()), "another view's": float((have == np.roll(want, 1, 0)).mean())}
    first["ok"] = first["equal"] >= (0.98 if dev == "cpu" else 0.999) and first["another view's"] < 0.05
    print("the normal tokens again:", json.dumps(first), flush=True)
    if not first["ok"]:
        raise SystemExit("the pixels do not give back the stored normal tokens: nothing is written")
    step = max(1, QUARTERS // (4 * FRAMES[t]))
    todo = [(lo, min(lo + step, len(W))) for lo in range(0, len(W), step)]
    todo = [(lo, hi) for lo, hi in todo if not (out / "parts" / f"{lo:07d}.npy").exists()]
    size = 8                                                                  # views a batch: 32 quarters, or 7 x 32
    b = [W[i:min(i + size, hi)] for lo, hi in todo for i in range(lo, hi, size)]
    stream, t0, done = pix.stream(({t: v[:, 1:].tolist()} for v in b), threads=2 if dev == "cpu" else 6, ahead=8), time.time(), 0
    for lo, hi in todo:
        z = []
        for i in range(lo, hi, size):
            im = next(stream)[t][0]
            im = im.to(torch.int32).to(dev, non_blocking=True)
            z.append(join(enc(quarters(native(t, im)))))
        z = np.concatenate(z).reshape(hi - lo, FRAMES[t], 784)
        p = out / "parts" / f"{lo:07d}.tmp"
        with open(p, "wb") as f:
            np.save(f, z)
        os.replace(p, p.with_suffix(".npy"))
        done += 4 * FRAMES[t] * (hi - lo)
        print(f"{t} {a.split}: {hi} of {len(W)} views, {done / (time.time() - t0):.0f} quarters a second", flush=True)
    tokens = np.concatenate([np.load(out / "parts" / f"{lo:07d}.npy") for lo in range(0, len(W), step)])
    if tokens.shape != (len(W), FRAMES[t], 784) or tokens.dtype != np.uint16:
        raise SystemExit(f"{tokens.shape} {tokens.dtype}")
    for name, v in (("tokens", tokens), ("views", W)):
        with open(out / f"{name}.tmp", "wb") as f:
            np.save(f, v)
        os.replace(out / f"{name}.tmp", out / f"{name}.npy")
    F.put(out / "metadata.json", {"task": t, "split": a.split, "tiny": a.tiny, "views": len(W), "frames": FRAMES[t], "quarter_px": SIDE[t] // 2, "enlarged": 224 / (SIDE[t] / 2), "gpu": gpu, "when": F.now(),
                                  "normal_tokens_again": first, "quarters_a_second": done / max(time.time() - t0, 1e-9), "codes_used": int(len(np.unique(tokens))), "code_sha256": ME,
                                  "tokens_sha256": F.sha(out / "tokens.npy"), "views_sha256": F.sha(out / "views.npy")})
    print("written", out, tokens.shape, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
