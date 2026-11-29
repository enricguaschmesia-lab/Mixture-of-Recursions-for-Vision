"""A2 universal map tokenizer, U2e (docs/plans/a2_universal_map_tokenizer.md, "U2e", pre-registered 2026-11-28): agent
B's f16 map tokenizer (step1_B_tok) with a BLOCK-LOCAL encoder, behind the same API (DEFAULT, MapTok, BTokenizer,
export, load), so B's own trainer and reader run it unchanged (umt_train.py, umt_read.py swap their module `T`).

The encoder encodes each 16-px block of the one-hot input alone: B's stem and residual conv stages applied to the
(B * g * g, 32, 16, 16) blocks (zero padding inside a block only), then a LayerNorm-MLP head to the FSQ dimensions. No
attention and no position embedding, so a block's code is a function of that block's pixels alone: every pure block of
one colour has one code, wherever it sits. The decoder is B's, unchanged (attention and a position embedding over the
grid, conv upsampling, 32 palette logits per pixel). step1_B_tok.py is imported, never edited (its sha256 is recorded in
every frozen B record).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from eo.experiments.segmentation import step1_B_tok as B
from eo.maps.palette import N_COLOURS
from eo.maps.tokenizers import sha256

CODE_PATH = Path(__file__).resolve()
FACTOR = B.FACTOR
FSQ = B.FSQ
colour_lut, rgb_to_index = B.colour_lut, B.rgb_to_index
DEFAULT = dict(B.DEFAULT, local_encoder=True)
ARCH_KEYS = tuple(DEFAULT)


class LocalEncoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.g = B._check(cfg)
        w, nb = cfg["widths"], cfg["enc_blocks"]
        self.stem = nn.Conv2d(N_COLOURS, w[0], cfg["stem"], stride=cfg["stem"])
        layers: list[nn.Module] = []
        for i in range(len(w)):
            layers += [B.ResBlock(w[i]) for _ in range(nb[i])]
            if i < len(w) - 1:
                layers.append(nn.Conv2d(w[i], w[i + 1], 4, stride=2, padding=1))
        layers += [B.gn(w[-1]), nn.SiLU()]
        self.convs = nn.Sequential(*layers)
        d = w[-1]
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg["mlp_ratio"] * d), nn.GELU(),
                                  nn.Linear(cfg["mlp_ratio"] * d, len(cfg["levels"])))

    def forward(self, onehot: torch.Tensor) -> torch.Tensor:
        n, c, s, _ = onehot.shape
        g = self.g
        b = s // g
        x = onehot.reshape(n, c, g, b, g, b).permute(0, 2, 4, 1, 3, 5).reshape(n * g * g, c, b, b)
        if self.stem.weight.is_contiguous(memory_format=torch.channels_last):
            x = x.contiguous(memory_format=torch.channels_last)
        h = self.convs(self.stem(x))                                  # (n g g, w[-1], 1, 1)
        z = self.head(h.flatten(1))                                   # (n g g, d)
        return z.reshape(n, g, g, -1).permute(0, 3, 1, 2).contiguous()


class MapTok(B.MapTok):
    def __init__(self, cfg: dict):
        nn.Module.__init__(self)
        self.cfg = {k: cfg[k] for k in ARCH_KEYS}
        assert self.cfg["local_encoder"], "umt_tok's MapTok is the block-local one"
        self.enc, self.fsq, self.dec = LocalEncoder(self.cfg), B.FSQ(self.cfg["levels"]), B.Decoder(self.cfg)
        self.register_buffer("lut", B.colour_lut(), persistent=False)


class BTokenizer(B.BTokenizer):
    def record(self) -> dict:
        r = super().record()
        r.update({"kind": "umt_local_maptok", "code": str(CODE_PATH), "code_sha256": sha256(str(CODE_PATH)),
                  "base_code": str(B.CODE_PATH), "base_code_sha256": sha256(str(B.CODE_PATH)),
                  "loader": (f"eo.experiments.segmentation.umt_tok.load('{self.weights}', 'cuda')"
                             if self.weights else None)})
        return r


export = B.export


def load(checkpoint: str, device: str = "cuda", batch: int = 16) -> BTokenizer:
    path = str(Path(checkpoint).resolve())
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = MapTok(ck["config"])
    model.load_state_dict(ck["state_dict"])
    sha = sha256(path)
    name = f"U_f16_{ck['config']['input_size']}_{model.fsq.n_codes}_{sha[:10]}"
    return BTokenizer(model, name, weights=path, sha=sha, batch=batch, device=device)
