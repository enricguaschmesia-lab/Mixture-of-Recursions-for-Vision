#!/usr/bin/env python
"""A4, BEN v2 Step 2: the input contract checked before tokenizing all 28,000 rows (`a2seg` env, GPU).

Rule 2 (CLAUDE.md): a handful of samples first, against broken controls that must visibly fail. The contract is
eo/geobench/benv2.py's; the rows come from the pack (eo/scripts/tokenize_benv2.py pack).

Round trip (24 val rows, seed 0; ben_roundtrip.py's arithmetic: encode -> decode, 50 steps, seed 0 -> physical,
scored by decode_eo.continuous_metrics in the v1-standardized space of the PHYSICAL image):
  S2: production; controls reversed bands, no standardization, x10^4.
  S1: production; controls VV/VH swapped (the file's order fed as the contract's), no standardization.
Token usage (production, 4,000 train rows, seed 0): codes used, entropy, and the JSD between code histograms
  against TerraMesh val (the set BEN v1's references were read against, at n = 4,000) and against our BEN v1 tokens
  (/data/enric/data/BigEarthNet/<MOD>_tok224), each beside the floors of disjoint halves at n / 2. Controls (2,000
  rows): S2 reversed bands and S1 swapped, against BEN v1.

**The rule (written 2026-11-30 before any BEN v2 token or round-trip number; A2 Step 2.4's, per modality):** a
modality fails iff its JSD against TerraMesh is above 2 x BEN v1's (S2L2A 0.0842, S1GRD 0.0129;
/data/enric/reports/ben/step1_token_stats.json) AND its round trip (rmse_z_ml7 median) is worse than TerraMesh's by
more than 50% (/data/enric/reports/ben/step1_roundtrip.json, terramesh_reference / terramesh_reference_S1GRD). Both
references are read from those files. Beside the rule, not deciding: JSD against BEN v1 should sit near the floors,
and each control must sit far above it.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python eo/experiments/bigearthnet/benv2_contract.py --expect-gpu "GTX TITAN X"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo"))
sys.path.insert(0, str(REPO / "eo" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eo.ben import preprocess as BP  # noqa: E402
from eo.geobench import benv2 as B, s2 as G  # noqa: E402
from eo.terramesh_tok import contract as C, tokenizers as T  # noqa: E402
from ben_roundtrip import roundtrip, score  # noqa: E402
from ben_token_stats import entropy, hist, jsd  # noqa: E402
import tokenize_benv2 as TB  # noqa: E402

OUT = Path("/data/enric/reports/benv2/step2_contract")
BEN_STATS = Path("/data/enric/reports/ben/step1_token_stats.json")
BEN_RT = Path("/data/enric/reports/ben/step1_roundtrip.json")
TM_VAL = Path("/data/enric/data/TerraMesh/val")
BEN_V1 = Path("/data/enric/data/BigEarthNet")
N_RT, N_JSD, N_CTRL = 24, 4000, 2000


def references() -> dict:
    st, rt = json.loads(BEN_STATS.read_text()), json.loads(BEN_RT.read_text())
    ref = {"S2L2A": {"ben_v1_jsd": st["S2L2A"]["jsd_ben_vs_terramesh"],
                     "terramesh_rt_ml7_median": rt["S2"]["terramesh_reference"]["rmse_z_ml7"]["median"],
                     "ben_v1_rt_ml7_median": rt["S2"]["bilinear"]["rmse_z_ml7"]["median"]},
           "S1GRD": {"ben_v1_jsd": st["S1GRD"]["jsd_ben_vs_terramesh"],
                     "terramesh_rt_ml7_median": rt["S1"]["terramesh_reference_S1GRD"]["rmse_z_ml7"]["median"],
                     "ben_v1_rt_ml7_median": rt["S1"]["S1GRD"]["rmse_z_ml7"]["median"]}}
    for r in ref.values():
        r["jsd_limit"], r["rt_limit"] = 2 * r["ben_v1_jsd"], 1.5 * r["terramesh_rt_ml7_median"]
    ref["sources"] = [str(BEN_STATS), str(BEN_RT)]
    return ref


def present_rows(root: Path, mod: str) -> tuple[np.ndarray, np.ndarray]:
    d = root / C.tok_dir_name(mod)
    return np.load(d / "tokens.npy", mmap_mode="r"), np.flatnonzero(np.load(d / "present.npy"))


def usage(toks: np.ndarray, mod: str, rng) -> dict:
    n, h = len(toks), len(toks) // 2
    perm = rng.permutation(n)
    a, a1, a2 = hist(toks), hist(toks[np.sort(perm[:h])]), hist(toks[np.sort(perm[h:2 * h])])
    out = {"n": int(n), "codes_used": int((a > 0).sum()), "entropy": entropy(a), "jsd_floor_benv2_halves": jsd(a1, a2)}
    for name, root in (("terramesh", TM_VAL), ("ben_v1", BEN_V1)):
        tt, rows = present_rows(root, mod)
        pick = rng.permutation(rows)[: 2 * n]
        t1, t2 = hist(tt[np.sort(pick[:n])]), hist(tt[np.sort(pick[n:2 * n])])
        th1, th2 = hist(tt[np.sort(pick[:h])]), hist(tt[np.sort(pick[h:2 * h])])
        out[f"jsd_vs_{name}"] = jsd(a, t1)
        out[f"jsd_floor_{name}_at_n"] = jsd(t1, t2)
        out[f"jsd_floor_{name}_halves"] = jsd(th1, th2)
        out[f"codes_used_{name}"] = int((t1 > 0).sum())
    return out


def encode_rows(tok, mod: str, rows: np.ndarray, control: str | None = None) -> np.ndarray:
    """Tokens of packed rows, built and encoded in chunks of tokenize_benv2.CHUNK (the encoder input of 4,000 S2 rows
    alone is 9.6 GB, more than the Titan X holds)."""
    return np.concatenate([TB.encode_fixed(tok, TB.encoder_input(mod, rows[s:s + TB.CHUNK], control=control)[0])
                           for s in range(0, len(rows), TB.CHUNK)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect-gpu", default="GTX TITAN X")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    gpu = torch.cuda.get_device_name(0)
    if a.expect_gpu and a.expect_gpu not in gpu:
        raise SystemExit(f"expected {a.expect_gpu}, CUDA returned {gpu}")
    import pandas as pd
    idx = pd.read_parquet(B.TOK_ROOT / "index.parquet")
    rng = np.random.default_rng(0)
    val = np.sort(rng.choice(idx.row.values[idx.split.values == "val"], N_RT, replace=False))
    train = np.sort(rng.choice(idx.row.values[idx.split.values == "train"], N_JSD, replace=False))
    ref = references()
    res = {"gpu": gpu, "rule": "fails iff JSD vs TerraMesh > 2 x BEN v1's AND rt_ml7 median > 1.5 x TerraMesh's",
           "references": ref, "val_rows": val.tolist(), "n_rt": N_RT, "n_jsd": N_JSD, "n_ctrl": N_CTRL}
    t0 = time.time()
    for mod in ("S2L2A", "S1GRD"):
        tok = T.build(mod, "cuda")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        r = {}
        if mod == "S2L2A":
            x = np.load(B.PACKED / "S2.npy", mmap_mode="r")[val]
            phys = B.s2_input(x, standardize_=False).cpu().numpy()
            variants = {"production": B.s2_input(x), "ctrl_reversed_bands": B.s2_input(x, band_perm=list(range(12))[::-1]),
                        "ctrl_no_standardization": B.s2_input(x, standardize_=False),
                        "ctrl_x1e4": B.s2_input(x, scale=1e4)}
            to_phys = G.destandardize
        else:
            x = np.load(B.PACKED / "S1_vhvv.npy", mmap_mode="r")[val]
            phys = B.s1_input(x, standardize_=False)[0].cpu().numpy()
            variants = {"production": B.s1_input(x)[0], "ctrl_swapped_vv_vh": B.s1_input(x, swap=True)[0],
                        "ctrl_no_standardization": B.s1_input(x, standardize_=False)[0]}
            to_phys = lambda z: BP.destandardize(z, "S1GRD")        # noqa: E731
        r["roundtrip"] = {k: score(phys, roundtrip(tok, v, to_phys), mod) for k, v in variants.items()}
        print(mod, "round trip", {k: round(v["rmse_z_ml7"]["median"], 4) for k, v in r["roundtrip"].items()},
              f"{time.time() - t0:.0f} s", flush=True)
        prod = encode_rows(tok, mod, train)
        r["usage"] = usage(prod, mod, np.random.default_rng(1))
        ctrl_name = "reversed" if mod == "S2L2A" else "swap"
        ctrl = encode_rows(tok, mod, train[:N_CTRL], control=ctrl_name)
        v1t, v1rows = present_rows(BEN_V1, mod)
        v1 = hist(v1t[np.sort(np.random.default_rng(2).permutation(v1rows)[:N_CTRL])])
        r["control_tokens"] = {"control": ctrl_name, "n": N_CTRL, "jsd_control_vs_ben_v1": jsd(hist(ctrl), v1),
                               "jsd_production_vs_ben_v1_same_n": jsd(hist(prod[:N_CTRL]), v1)}
        j, rt = r["usage"]["jsd_vs_terramesh"], r["roundtrip"]["production"]["rmse_z_ml7"]["median"]
        lim = ref[mod]
        r["rule"] = {"jsd": j, "jsd_limit": lim["jsd_limit"], "jsd_above": bool(j > lim["jsd_limit"]),
                     "rt_ml7": rt, "rt_limit": lim["rt_limit"], "rt_worse": bool(rt > lim["rt_limit"]),
                     "fails": bool(j > lim["jsd_limit"] and rt > lim["rt_limit"])}
        print(mod, "usage", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r["usage"].items()}, flush=True)
        print(mod, "controls", r["control_tokens"], "\n", mod, "rule", r["rule"], flush=True)
        res[mod] = r
        del tok
        torch.cuda.empty_cache()
    res["seconds"] = round(time.time() - t0, 1)
    res["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "contract.json").write_text(json.dumps(res, indent=1))
    print("wrote", out / "contract.json")


if __name__ == "__main__":
    main()
