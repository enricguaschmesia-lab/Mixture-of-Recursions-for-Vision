"""GEO-Bench-2's BigEarthNet v2: the pinned file, its reader, its labels and its input contract (A4, BEN v2 Step 2).

The file is the one GeoBenchV2 0.9 pins (`geobench_v2/datasets/benv2.py`, `sha256str`): aialliance/benv2 at
20ac9131 (the Hub's head), one tortilla of 9,099,097,346 bytes. GEO-Bench-2 built it with
`geobench_v2/generate_benchmark/benv2.py`: random 20,000 / 4,000 / 4,000 subsets (random_state 24) of reBEN's official
train / validation / test splits. What Step 1 measured (`eo/experiments/bigearthnet/benv2_inspect.py`, 3,000 train and
val patches; docs/plans/a4_ben_v2.md):

  S1   float32 dB, (2, 120, 120), stored (VH, VV): the generator writes `s1_bands = ["VH", "VV"]`. GeoBenchV2's loader
       names band 0 "VV" (and its stats carry the swap: "VV" -18.96, "VH" -12.09). Measured: band 0 -19.16 dB, band 1
       -12.46 dB, band 1 brighter in 99.2% of patches. CLAUDE.md rule 3: the generator is the code that wrote the file.
  S2   uint16 DN, (12, 120, 120), bands in our contract's order; every band read at 120 px with bilinear resampling by
       the generator (so the 20 m and 60 m bands arrive upsampled). No BOA offset: every product is N9999, and
       clean.py's cross-check fires on none of 3,000 (its control, +1,000 DN, on all).
  labels the 19 classes of our v1 work in SMARTIES' order (`eo/ben/labels.NEW_LABELS`), with one spelling of
       GEO-Bench-2's: "Transitional woodland, shrub".

The contract, as BEN v1's (`eo/ben/preprocess.py`) and A2's (`eo/geobench/s2.py`):
  S2 -> S2L2A tokenizer: one bilinear interpolation 120 -> 224 (align_corners False), V1_TOK_MEAN/STD, no offset
        added or removed.
  S1 -> S1GRD tokenizer: (VH, VV) -> (VV, VH), dB as stored, non-finite -> the v1 mean before the interpolation
        (none seen), one bilinear 120 -> 224 in dB, V1_TOK_MEAN/STD.

Test rows: their rasters may be read for tokenizing; their labels are never read here (`table()` leaves them -1). The
protocol's test read is the only place that opens them. Positions, not labels, index the tortilla (REFERENCE: a
tortilla frame's `read(i)` takes a position).

Runs in `a2seg` (tacoreader, rasterio); the contract functions need only numpy and torch.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch

from eo.ben import labels as L
from eo.ben import preprocess as BP
from eo.geobench import s2 as G
from eo.terramesh_tok import contract as C

ROOT = Path("/data/enric/data/geobench2/benv2")
FILE = ROOT / "geobench_benv2.tortilla"
SHA256 = "821c2f429c3e85c158c758bbb215bf61170a2451a11284efaf0f89cef97e468a"     # GeoBenchV2 0.9's sha256str
REV = "20ac91314d2959d585faef744e07a2beb219759d"
TOK_ROOT = ROOT / "tok"
PACKED = ROOT / "packed"
COUNTS = {"train": 20000, "val": 4000, "test": 4000}
SPLIT_NAMES = {"train": "train", "validation": "val", "test": "test"}
NATIVE = 120
S1_FILE_ORDER = ("VH", "VV")                       # generate_benchmark/benv2.py: s1_bands = ["VH", "VV"]
S1_TO_CONTRACT = (1, 0)                            # file (VH, VV) -> contract (VV, VH)
assert [S1_FILE_ORDER[j] for j in S1_TO_CONTRACT] == [b.upper() for b in C.BAND_ORDER["S1GRD"]]
S2_FILE_ORDER = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
assert list(S2_FILE_ORDER) == list(C.BAND_ORDER["S2L2A"]), "BEN v2's S2 bands are not in the contract's order"
ALIAS = {"Transitional woodland, shrub": "Transitional woodland/shrub"}       # GEO-Bench-2's spelling -> SMARTIES'
CLASS_OF = {n: i for i, n in enumerate(L.NEW_LABELS)}
N_CLASSES = len(L.NEW_LABELS)


@lru_cache(maxsize=None)
def _taco():
    import tacoreader
    return tacoreader.load(str(FILE))


def multi_hot(names: Sequence[str], alias: Optional[dict] = None) -> np.ndarray:
    """GEO-Bench-2 label names -> (19,) int8 in the canonical order. An unknown name raises."""
    al = ALIAS if alias is None else alias
    v = np.zeros(N_CLASSES, np.int8)
    for n in names:
        v[CLASS_OF[al.get(n, n)]] = 1
    return v


def table() -> pd.DataFrame:
    """One row per tortilla position: pos, split, patch_id, date, lat, lon, country, labels19 (train and val only;
    test rows hold -1 in every class)."""
    df = _taco()
    split = pd.Series(df["tortilla:data_split"].values).map(SPLIT_NAMES)
    if split.isna().any():
        raise ValueError(f"unknown split names: {sorted(set(df['tortilla:data_split'].values) - set(SPLIT_NAMES))}")
    ids = [str(x) for x in df["patch_id"].values]
    lab = np.full((len(df), N_CLASSES), -1, np.int8)
    for i in np.flatnonzero(split.values != "test"):
        lab[i] = multi_hot(list(df["labels"].values[i]))
    out = pd.DataFrame({"pos": np.arange(len(df)), "split": split.values, "patch_id": ids,
                        "date": [f"{p.split('_')[2][:4]}-{p.split('_')[2][4:6]}-{p.split('_')[2][6:8]}" for p in ids],
                        "lat": np.asarray(df["lat"].values, float), "lon": np.asarray(df["lon"].values, float),
                        "country": [str(x) for x in df["country"].values]})
    out["labels19"] = list(lab)
    got = out.split.value_counts().to_dict()
    if got != COUNTS:
        raise ValueError(f"split counts {got} != {COUNTS}")
    return out


def sample(pos: int) -> dict:
    """The rasters at tortilla position `pos`, as stored: s1 (2, 120, 120) float32 dB (VH, VV); s2 (12, 120, 120)."""
    import rasterio
    row = _taco().read(int(pos))
    with rasterio.open(row.read(0)) as src:            # GeoBenchV2's loader: read(0) is S1, read(1) is S2
        s1 = src.read()
    with rasterio.open(row.read(1)) as src:
        s2 = src.read()
    assert s1.shape == (2, NATIVE, NATIVE) and s2.shape == (12, NATIVE, NATIVE), (s1.shape, s2.shape)
    return {"s1": s1, "s2": s2}


def s1_contract_order(s1_file: np.ndarray) -> np.ndarray:
    """(..., 2, H, W) as stored (VH, VV) -> (..., 2, H, W) in the contract's (VV, VH)."""
    return np.asarray(s1_file)[..., list(S1_TO_CONTRACT), :, :]


def s2_input(s2_dn, device: str = "cuda", *, standardize_: bool = True, band_perm: Optional[Sequence[int]] = None,
             scale: float = 1.0) -> torch.Tensor:
    """(B, 12, 120, 120) DN -> (B, 12, 224, 224) S2L2A encoder input. `band_perm` and `scale` exist only for the broken
    controls (wrong band order, x10^4), and `standardize_=False` gives the physical image (raw DN control, references)."""
    x = torch.as_tensor(np.asarray(s2_dn), dtype=torch.float32, device=device)
    assert x.shape[1:] == (12, NATIVE, NATIVE), x.shape
    return G._finish(G.resample(x), standardize_, band_perm, scale)


def s1_input(s1_file, device: str = "cuda", *, standardize_: bool = True, swap: bool = False
             ) -> tuple[torch.Tensor, int]:
    """(B, 2, 120, 120) dB as stored (VH, VV) -> (B, 2, 224, 224) S1GRD encoder input and the non-finite count.
    `swap=True` is the broken control: the file's order fed as if it were the contract's."""
    x = np.asarray(s1_file) if swap else s1_contract_order(s1_file)
    assert x.shape[1:] == (2, NATIVE, NATIVE), x.shape
    return BP.s1_batch(np.ascontiguousarray(x), device, tokenizer="S1GRD", standardize=standardize_)
