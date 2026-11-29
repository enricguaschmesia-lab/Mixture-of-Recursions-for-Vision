"""KuroSiwo's inputs for TerraMind's tokenizers (the universal map tokenizer plan's G2, pre-registered 2026-11-29;
docs/plans/a2_universal_map_tokenizer.md, "G2").

Each sample gives four input blocks, in sequence order (FRAMES): its DEM, then the three S1 acquisitions in date order
(pre_event_1, pre_event_2, post_event; GeoBenchV2's loader feeds all three by default). The tortilla holds the flood
date only, not the acquisition dates, so the layout carries no date block: the order fixes each block's role.

  S1 -> S1GRD: KuroSiwo stores linear sigma0 (VV, VH). TerraMind's S1GRD tokenizer standardises sigma0 in dB
       (contract V1_TOK_MEAN/STD["S1GRD"]), so x -> 10 log10(max(x, DB_FLOOR)). A pixel flagged invalid
       (invalid_data = 0) or NaN becomes NaN, and the contract's NaN policy (preprocess.fill_nan: the per-channel
       mean, so exactly 0 after standardisation) fills it.
  DEM  -> DEM: metres, as TerraMesh's DEM. KuroSiwo's DEMs carry SRTM's -32768 nodata in about 1.5% of samples
       (resampled, so also blends between it and real heights, down to -100 m) and some NaN: every value below
       DEM_NODATA_BELOW (-100 m; real ground in its 600-sample check sits above -20 m) becomes NaN, and the same NaN
       policy fills it. GeoBenchV2's loader passes these values through standardised (its DEM std of 1,410.8 m carries
       them); TerraMind's DEM tokenizer would see them at -35 standard deviations. Invalid S1 pixels keep their
       elevation (the DEM is not an acquisition).
Each block is the sample's native 224 px, the contract's crop: 14 x 14 = 196 tokens. The view's dihedral variant k is
applied to the raster before encoding (eo/geobench/s2.dihedral), as for every A2 input.

Runs in `a2seg` (numpy, torch; the contract modules only).
"""
from __future__ import annotations

import numpy as np
import torch

from eo.terramesh_tok import contract as C
from eo.terramesh_tok.preprocess import fill_nan

FRAMES = ("dem", "pre_1", "pre_2", "post")
MODALITY = {"dem": "DEM", "pre_1": "S1GRD", "pre_2": "S1GRD", "post": "S1GRD"}
DB_FLOOR = 1e-5                                   # -50 dB: KuroSiwo's smallest train values sit near 1e-5
DEM_NODATA_BELOW = -100.0                         # m: SRTM's -32768 nodata and its resampled blends


def s1_db(lin: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(2, H, W) linear sigma0 and the (H, W) valid flag -> (2, H, W) float32 dB, NaN where invalid or NaN."""
    x = np.asarray(lin, dtype=np.float64)
    db = 10.0 * np.log10(np.maximum(x, DB_FLOOR))
    db[np.isnan(x)] = np.nan
    db[:, np.asarray(valid) == 0] = np.nan
    return db.astype(np.float32)


def physical(sample: dict, frame: str) -> np.ndarray:
    """One block's physical raster (C, 224, 224) float32 before the NaN fill: dB for S1, metres for the DEM."""
    if MODALITY[frame] == "S1GRD":
        return s1_db(sample[frame], sample["invalid"])
    dem = np.array(sample["dem"], dtype=np.float32)
    dem[dem < DEM_NODATA_BELOW] = np.nan
    return dem


def encoder_input(x: np.ndarray, modality: str) -> tuple[torch.Tensor, int]:
    """(B, C, 224, 224) physical rasters of one modality -> the standardised encoder input, and the NaN count filled:
    preprocess.prepare's arithmetic (fill_nan with the v1 mean, then (x - mean) / std) without its 264-px crop."""
    assert x.ndim == 4 and x.shape[1] == C.N_CHANNELS[modality] and x.shape[-1] == C.CROP, x.shape
    mean, std = C.V1_TOK_MEAN[modality], C.V1_TOK_STD[modality]
    out, n = [], 0
    for a in np.asarray(x, dtype=np.float32):
        a, k = fill_nan(a, modality, mean)
        out.append(a)
        n += k
    t = torch.from_numpy(np.stack(out))
    m = torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1)
    return (t - m) / s, n
