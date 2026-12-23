#!/usr/bin/env python
"""Paper C, TerraMind-B fine-tuned with one decoder per level: what one training step costs on the workstation's cards.

A cost and wiring check only. It trains for a few steps on MM-5B TRAINING crops, saves no weights and scores nothing.
`mor` env. One process per setting, so each peak memory is its own:
    python eo/experiments/paper_c/terramind_ft_cost.py --expect-gpu "TITAN V" --decoder unet --batch 32 --out <file.jsonl>

The network is TerraTorch's own parts (registry), wired as IBM's released segmentation configs wire them:
terramind_v1_base, layers 2, 5, 8 and 11, ReshapeTokensToImage, LearnedInterpolateToPyramidal, UNetDecoder
[512, 256, 128, 64] (or UperNetDecoder), a head with dropout 0.1, logits resized to the crop. One encoder; each level has its own
pyramid, decoder and head, so the levels share the encoder and nothing else.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "eo"), str(Path(__file__).resolve().parent)]

ROOT5 = Path("/data/enric/data/mm5b_r5/mm5b/tok")
PIX = Path("/data/enric/reports/paper_c/consistency/step6/pix/cache/P.npy")
INDICES = [2, 5, 8, 11]                       # the released configs' layers for the base model
CLASSES = {"mm5b": (5, 10, 19), "reben": (6, 16, 32)}      # per level, with 0 = unlabelled


class Level(nn.Module):
    """One level: the released configs' necks, decoder and head."""

    def __init__(self, dims: list, decoder: str, n: int):
        super().__init__()
        from terratorch.models.heads import SegmentationHead
        from terratorch.registry import TERRATORCH_DECODER_REGISTRY as D, TERRATORCH_NECK_REGISTRY as N
        self.select = N.build("SelectIndices", dims, indices=INDICES)
        c = self.select.process_channel_list(dims)
        self.reshape = N.build("ReshapeTokensToImage", c, remove_cls_token=False)
        c = self.reshape.process_channel_list(c)
        self.pyramid = N.build("LearnedInterpolateToPyramidal", c)
        c = self.pyramid.process_channel_list(c)
        self.decoder = (D.build("UNetDecoder", c, channels=[512, 256, 128, 64]) if decoder == "unet"
                        else D.build("UperNetDecoder", c, channels=256))
        self.head = SegmentationHead(self.decoder.out_channels, n, dropout=0.1)

    def forward(self, feats, size):
        x = self.decoder([f.clone() for f in self.pyramid(self.reshape(self.select(feats)))])
        return F.interpolate(self.head(x), size=size, mode="bilinear")


class ThreeLevels(nn.Module):
    def __init__(self, classes=CLASSES["mm5b"], decoder: str = "unet", modalities=("S2L2A",), pretrained: bool = True,
                 levels=(1, 2, 3), checkpoint: bool = False):
        super().__init__()
        from terratorch.registry import BACKBONE_REGISTRY
        self.encoder = BACKBONE_REGISTRY.build("terramind_v1_base", pretrained=pretrained, modalities=list(modalities), merge_method="mean")
        dims = list(self.encoder.out_channels)
        self.levels = nn.ModuleDict({f"L{k}": Level(dims, decoder, classes[k - 1]) for k in levels})
        if checkpoint:
            from torch.utils.checkpoint import checkpoint as ck
            for b in self.encoder.encoder:
                b.forward = (lambda f: lambda *a, **k: ck(f, *a, use_reentrant=False, **k))(b.forward)

    def forward(self, x: dict):
        size = next(iter(x.values())).shape[-2:]
        f = self.encoder(x)
        return {k: m(f, size) for k, m in self.levels.items()}


def millions(m) -> float:
    return round(sum(p.numel() for p in m.parameters()) / 1e6, 2)


def digest(m) -> str:
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode()), h.update(v.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def crops(n: int):
    """n MM-5B training crops and their labels at three levels (0 = unlabelled), from two small caches: E7's standardized ten
    bands and the 5% root's L3 labels, L1 and L2 by the tree. B01 and B09 are copies of B02 and B8A here: this times a step,
    and a real run takes the tokenizer's own fill."""
    import pandas as pd
    import mm5b_checks as MC
    v = pd.read_parquet(ROOT5 / "views.parquet", columns=["view", "k", "split", "sample_idx"])
    c = v[v.k == 0].sort_values("view").reset_index(drop=True)
    x10 = np.load(PIX, mmap_mode="r")
    assert len(c) == len(x10)
    r = np.flatnonzero((c.split == "train").to_numpy())
    r = r[np.linspace(0, len(r) - 1, n).astype(int)]
    x = np.stack([np.asarray(x10[i], np.float32) for i in r])
    b = [0, 0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9]              # B01 <- B02 ... B09 <- B8A, in the tokenizer's band order
    row = {int(q): i for i, q in enumerate(np.load(ROOT5 / "LABELS_L3" / "samples.npy"))}
    lab = np.load(ROOT5 / "LABELS_L3" / "labels.npy", mmap_mode="r")
    y3 = np.stack([np.asarray(lab[row[int(q)]]) for q in c.sample_idx.to_numpy()[r]])
    lut = {"L1": MC.L3_TO_L1, "L2": MC.L3_TO_L2, "L3": {i: i for i in range(1, 19)}}
    y = {k: torch.from_numpy(np.array([0] + [m[i] for i in range(1, 19)], np.int64)[y3]) for k, m in lut.items()}
    return torch.from_numpy(x[:, b]), y


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--expect-gpu", required=True)
    p.add_argument("--decoder", choices=("unet", "upernet"), default="unet")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--s1", action="store_true", help="add an S1 input of random values (cost only)")
    p.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    p.add_argument("--checkpoint", action="store_true")
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.manual_seed(42)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    x12, y = crops(64)
    mods = ("S2L2A", "S1GRD") if a.s1 else ("S2L2A",)
    m = ThreeLevels(decoder=a.decoder, modalities=mods, levels=a.levels, checkpoint=a.checkpoint)
    rand = ThreeLevels(decoder=a.decoder, modalities=mods, levels=a.levels, pretrained=False)
    torch.set_float32_matmul_precision("highest")             # importing terratorch lowers it
    name = torch.cuda.get_device_name(0)
    if torch.cuda.device_count() != 1 or a.expect_gpu not in name:
        raise SystemExit(f"the card is {name!r} ({torch.cuda.device_count()} visible), not one {a.expect_gpu!r}")
    r = {"when": time.strftime("%F %T"), "gpu": name, **{k: v for k, v in vars(a).items() if k not in ("out", "expect_gpu")},
         "params_encoder_M": millions(m.encoder), "params_per_level_M": {k: millions(v) for k, v in m.levels.items()},
         "pretrained_differs_from_random": digest(m.encoder) != digest(rand.encoder)}
    del rand
    m.cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=a.precision == "fp16")
    amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=a.precision == "fp16")
    g = torch.Generator().manual_seed(0)
    s1 = torch.randn(64, 2, 224, 224, generator=g)
    ts, losses = [], []

    def batch(ix):
        d = {"S2L2A": x12[ix].cuda()}
        if a.s1:
            d["S1GRD"] = s1[ix].cuda()
        return d, {k: y[k][ix].cuda() for k in m.levels}
    try:
        m.train()
        for i in range(a.steps):
            x, t = batch(torch.randint(0, 64, (a.batch,), generator=g))
            torch.cuda.synchronize()
            t0 = time.time()
            with amp():
                o = m(x)
            loss = sum(F.cross_entropy(o[k].float(), t[k], ignore_index=0) for k in o) / len(o)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize()
            ts.append(time.time() - t0)
            losses.append(round(float(loss.detach()), 4))
        r["train_peak_GiB"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
        m.eval()
        te = []
        with torch.no_grad(), amp():
            for i in range(6):
                x, _ = batch(torch.arange(a.batch) % 64)
                torch.cuda.synchronize()
                t0 = time.time()
                m(x)
                torch.cuda.synchronize()
                te.append(time.time() - t0)
        r |= {"s_per_step": round(float(np.median(ts[5:])), 4), "ms_per_crop_train": round(1e3 * float(np.median(ts[5:])) / a.batch, 2),
              "ms_per_crop_eval": round(1e3 * float(np.median(te[1:])) / a.batch, 2),
              "loss_first5": losses[:5], "loss_last5": losses[-5:], "finite": bool(np.isfinite(losses).all()), "scale": scaler.get_scale()}
    except torch.cuda.OutOfMemoryError as e:
        r |= {"oom": str(e)[:160], "steps_done": len(ts)}
    with a.out.open("a") as f:
        f.write(json.dumps(r) + "\n")
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
