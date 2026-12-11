"""Paper C, MoR analyses, M-A6: DEM across seeds. (a) Is the seeds' disagreement on DEM a tie? (b) Does the DEM
tokenizer write the cell into its codes? (c) Does the tie cost anything?

Written 2026-12-10 23:45 CET, before any of its numbers (docs plans/paper_c_mor_analyses.md, M-A6, defined 9-10 Dec;
the details below are fixed here). Commands: `ties` (a, `.venv`, CPU); `tokenizer` (b, `mor`, GTX Titan X, fp32);
`assign` (c, CPU: writes the depth assignments), then eval_checkpoint.py --modes assign on the Titan X (queue), then
`force_read` (c, CPU).

DATA. E1's 4,416 held-out rows. DEM tokens in the input frame (the position whose input token is a DEM code: the
router decides on that state). A DEM code's id is the input token (Read-1's label at the previous position).
Depths: M-A1's router-only captures (A42, A43; ten saves; fp32 and fp16); R42 from Read-1 at 3300 (the same draw at
every save).

(a) TIES. Per run, save and precision, for each DEM code seen >= 20 times: its share at depth 1. The SHALLOW SET is
the codes at depth 1 in >= 90% of their occurrences. Then:
  * J = the Jaccard overlap of A42's and A43's shallow sets (and each A seed's with R42's, the control);
  * OUT = the share of the A42 - A43 difference in DEM's mean depth carried by tokens whose code is in neither
    shallow set (codes seen < 20 times count as outside): sum over those codes of w_c (d42_c - d43_c), over the
    whole difference, w_c the code's share of DEM tokens;
  * beside: the shallow sets' Jaccard across saves within a seed, and their share of DEM tokens.
  RULE (fp32, saves 990, 1980 and 3300): the non-reproduction IS A TIE iff J >= 0.5 and OUT >= 0.8 at all three
  saves, and R42's Jaccard with each A seed is <= 0.1 (otherwise VOID). It is "the seeds disagree on DEM itself" iff
  J < 0.5 at all three saves; otherwise "mixed". fp16 by the same rule beside; all ten saves shown.

(b) THE TOKENIZER. The DEM scenes of E1's first 64 rows (val's raw tars), prepared as the contract prepares them
(`preprocess.prepare`: the 224 centre crop, standardised), encoded at batch 32 (the recorded contract), fp32,
matmul precision "highest". Each scene is also encoded rolled circularly by 16 px (one cell) and by 112 px (seven
cells) along both axes. CONTENT AGREEMENT: the share of cells whose code, after the code grid is rolled back, equals
the unrolled scene's code, over the cells >= 2 cells from the border in both frames (which also keeps them >= 2
cells from the roll's seam). CELL AGREEMENT beside it: the same cells compared without rolling back. A constant
scene (0 in standardised units): the number of distinct codes over the interior cells (rows and columns 2-11) and over
all 196. The S2L2A tokenizer gets the same test (S2 corrected with `clean.correct_s2`), as the comparison.
  PLANTED CONTROL, which must fire: a fixed checkerboard of 16-px cells, +-1 in standardised units, added to every
  band AFTER the roll (so it stays in image coordinates while the content moves). Its content agreement at the
  16-px roll must fall >= 0.20 below the unplanted one, for each tokenizer, or (b) is VOID.
  RULE: a tokenizer FOLLOWS CONTENT iff content agreement >= 0.8 at both rolls and the constant scene's interior holds
  <= 2 distinct codes; it WRITES THE CELL iff content agreement <= 0.5 at either roll or the constant interior holds
  >= 10 distinct codes; otherwise "partial".

(c) THE COST. Per A seed at checkpoint-3300, fp32 (GTX Titan X), four E1 passes in DepthOverride's `assign` mode:
  zero   every position left to the router (0);
  own    the TIED positions (DEM input tokens whose code is outside the seed's shallow set at 3300, fp32) at the depth
         the router gave them (M-A1's capture);
  tied2  the tied positions at depth 2;  tied3  at depth 3.
  `assign` swaps every position's logits with a 1e-4 margin, even where it keeps the router's choice, so own is
  compared with zero, not with a plain router pass. FORCING CONTROL: own's per-token CE must equal zero's exactly,
  zero's DEM CE must be within 1e-4 nats of Read-1's router pass, and every pass's captured depths must equal its
  assignment where one is given. Otherwise (c) is VOID.
  Read: DEM's CE (the mean CE of positions predicting a DEM token) minus zero's, and the mean passes over DEM's input
  positions; the other image slots' CE change beside.
  RULE: the tie is CHEAP iff |dCE_DEM| <= 0.01 nats for tied2 and tied3 on both seeds; COSTLY iff >= 0.03 for either
  on either seed; otherwise "between". (B0's old cell: <= 0.008 nats for a different table at equal compute.)
Outputs: /data/enric/reports/paper_c/mor_meeting/ma6/{ties.json, tokenizer.json, assign/*.npz, passes/, force.json,
verdicts.md}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

CAP = Path("/data/enric/reports/paper_c/mor_meeting/captures")
READ1 = Path("/data/enric/reports/mor_mix/read1")
OUT = Path("/data/enric/reports/paper_c/mor_meeting/ma6")
PIX = Path("/data/enric/reports/paper_c/mor_meeting/ma3/pixels.npz")
SAVES = [330 * k for k in range(1, 11)]
VSAVES = (990, 1980, 3300)
SEEDS = ("A42", "A43")
PRECS = ("fp32", "fp16")
DEM, MIN_N, SHALLOW = 4, 20, 0.9
ARMS = ("zero", "own", "tied2", "tied3")


# ---------------------------------------------------------------- shared
def dem_codes():
    """-> (mask [R, L] of DEM input positions, code [R, L]) from Read-1's labels (codes do not depend on the save)."""
    z = np.load(READ1 / "e1_fp32" / "e1_A42" / "checkpoint-3300" / "tokens_router.npz")
    im, lab = z["input_mod"], z["label"]
    code = np.full(lab.shape, -1, np.int64)
    code[:, 1:] = lab[:, :-1]
    mask = im == DEM
    assert (code[mask] >= 0).all()
    return mask, code


def depth(run, ckpt, prec):
    if run == "R42":
        return np.load(READ1 / f"e1_{prec}" / "e1_R42" / "checkpoint-3300" / "tokens_router.npz")["depth"]
    return np.load(CAP / run / f"checkpoint-{ckpt}" / prec / "router.npz")["depth"]


def code_table(d, mask, code):
    """-> {code: (n, share at depth 1, mean depth)} over DEM input tokens."""
    c, dd = code[mask], d[mask].astype(np.float64)
    u, inv = np.unique(c, return_inverse=True)
    n = np.bincount(inv)
    s1 = np.bincount(inv, weights=(dd == 1)) / n
    md = np.bincount(inv, weights=dd) / n
    return u, n, s1, md


def shallow(u, n, s1):
    return set(u[(n >= MIN_N) & (s1 >= SHALLOW)].tolist())


def jacc(a, b):
    return 1.0 if not a and not b else len(a & b) / len(a | b)


# ---------------------------------------------------------------- (a)
def cmd_ties(_a):
    OUT.mkdir(parents=True, exist_ok=True)
    mask, code = dem_codes()
    res = {"units": {}, "verdict": {}}
    sets = {}
    for p in PRECS:
        tr = code_table(depth("R42", 3300, p), mask, code)
        sets[("R42", p)] = shallow(tr[0], tr[1], tr[2])
        for c in SAVES:
            t = {r: code_table(depth(r, c, p), mask, code) for r in SEEDS}
            for r in SEEDS:
                sets[(r, c, p)] = shallow(*t[r][:3])
            u = t["A42"][0]
            assert np.array_equal(u, t["A43"][0])
            w = t["A42"][1] / t["A42"][1].sum()
            diff = w * (t["A42"][3] - t["A43"][3])
            outside = np.array([x not in sets[("A42", c, p)] and x not in sets[("A43", c, p)] for x in u.tolist()])
            tot = diff.sum()
            res["units"][f"{c}|{p}"] = {
                "J": jacc(sets[("A42", c, p)], sets[("A43", c, p)]),
                "J_R42": {r: jacc(sets[(r, c, p)], sets[("R42", p)]) for r in SEEDS},
                "n_shallow": {r: len(sets[(r, c, p)]) for r in SEEDS},
                "shallow_token_share": {r: float(w[np.isin(u, list(sets[(r, c, p)]))].sum()) for r in SEEDS},
                "mean_depth": {r: float((w * t[r][3]).sum()) for r in SEEDS},
                "diff": float(tot), "OUT": float(diff[outside].sum() / tot) if tot != 0 else float("nan"),
                "codes_seen_20": int((t["A42"][1] >= MIN_N).sum()), "codes": int(len(u))}
        res.setdefault("n_shallow_R42", {})[p] = len(sets[("R42", p)])
        for r in SEEDS:
            res[f"J_across_saves_{r}_{p}"] = {f"{a}-{b}": jacc(sets[(r, a, p)], sets[(r, b, p)])
                                              for a, b in zip(SAVES[:-1], SAVES[1:])}
        U = [res["units"][f"{c}|{p}"] for c in VSAVES]
        if any(max(x["J_R42"].values()) > 0.1 for x in U):
            v = "void (random router)"
        elif all(x["J"] >= 0.5 and x["OUT"] >= 0.8 for x in U):
            v = "a tie"
        elif all(x["J"] < 0.5 for x in U):
            v = "the seeds disagree on DEM itself"
        else:
            v = "mixed"
        res["verdict"][p] = v
    res["ran"] = time.strftime("%F %T")
    (OUT / "ties.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"verdict": res["verdict"], **{k: res["units"][k] for k in ("990|fp32", "1980|fp32", "3300|fp32")}},
                     indent=1))


# ---------------------------------------------------------------- (b)
def cmd_tokenizer(_a):
    sys.path.insert(0, "/home/enric/code/Mixture-of-Recursions-for-Vision/eo")
    import pandas as pd
    import torch
    from terramesh_tok import clean as CL, io as tio, preprocess as P, tokenizers as T
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1 and "TITAN X" in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)
    rows = np.load(PIX)["rows"][:64]
    idx = pd.read_parquet(Path(tio.ROOT) / "tok_index.parquet").set_index("row").loc[rows]
    lab = CL.load_labels(Path("/data/enric/data/TerraMesh/val_clean")).set_index("row").loc[rows]
    res = {"rows": rows.tolist(), "card": torch.cuda.get_device_name(0)}
    for mod in ("DEM", "S2L2A"):
        tok = T.build(mod, device="cuda:0")
        torch.set_float32_matmul_precision("highest")
        xs = []
        for r, (stem, shard) in zip(rows, zip(idx.stem, idx.source_shard)):
            _, a = tio.read_sample(mod, shard, stem)
            if mod == "S2L2A":
                a = CL.correct_s2(a, bool(lab.loc[r, "offset"]))
            x, _ = P.prepare(a, mod, device="cpu")
            xs.append(x)
        X = torch.cat(xs)                                             # (64, C, 224, 224)
        g = np.arange(224) // 16
        pat = torch.from_numpy(np.where((g[:, None] + g[None, :]) % 2 == 0, 1.0, -1.0).astype(np.float32))

        def enc(Z):
            out = [T.encode(tok, Z[i:i + 32].cuda()).cpu().numpy() for i in range(0, len(Z), 32)]
            return np.concatenate(out)                                # (64, 14, 14)
        O, Op = enc(X), enc(X + pat)
        r_mod = {}
        for k in (1, 7):
            R = enc(torch.roll(X, (16 * k, 16 * k), dims=(-2, -1)))
            Rp = enc(torch.roll(X, (16 * k, 16 * k), dims=(-2, -1)) + pat)
            back, backp = np.roll(R, (-k, -k), axis=(1, 2)), np.roll(Rp, (-k, -k), axis=(1, 2))
            ok = np.array([2 <= i <= 11 and 2 <= (i + k) % 14 <= 11 for i in range(14)])
            m = ok[:, None] & ok[None, :]
            r_mod[f"roll{16 * k}"] = {"content": float((back[:, m] == O[:, m]).mean()),
                                      "cell": float((R[:, m] == O[:, m]).mean()),
                                      "content_planted": float((backp[:, m] == Op[:, m]).mean()),
                                      "cells_compared": int(m.sum())}
        C0 = enc(torch.zeros_like(X[:32]))[0]
        r_mod["constant"] = {"distinct_interior": int(np.unique(C0[2:12, 2:12]).size),
                             "distinct_all": int(np.unique(C0).size)}
        r_mod["batch_check_equal_codes_to_stored"] = None
        if mod in ("DEM", "S2L2A"):
            from terramesh_tok import contract as Cn
            stored = np.load(Path("/data/enric/data/TerraMesh/val_clean") / Cn.tok_dir_name(mod) / "tokens.npy",
                             mmap_mode="r")[rows].reshape(64, 14, 14)
            r_mod["batch_check_equal_codes_to_stored"] = float((stored == O).mean())
        ca = [r_mod[f"roll{16 * k}"]["content"] for k in (1, 7)]
        plant_ok = r_mod["roll16"]["content"] - r_mod["roll16"]["content_planted"] >= 0.20
        di = r_mod["constant"]["distinct_interior"]
        if not plant_ok:
            v = "void (planted control)"
        elif min(ca) >= 0.8 and di <= 2:
            v = "follows content"
        elif min(ca) <= 0.5 or di >= 10:
            v = "writes the cell"
        else:
            v = "partial"
        r_mod["verdict"], r_mod["plant_ok"] = v, plant_ok
        res[mod] = r_mod
        print(mod, json.dumps(r_mod), flush=True)
        del tok
        torch.cuda.empty_cache()
    res["ran"] = time.strftime("%F %T")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tokenizer.json").write_text(json.dumps(res, indent=1) + "\n")


# ---------------------------------------------------------------- (c)
def cmd_assign(_a):
    mask, code = dem_codes()
    (OUT / "assign").mkdir(parents=True, exist_ok=True)
    meta = {}
    for r in SEEDS:
        d = depth(r, 3300, "fp32")
        u, n, s1, _ = code_table(d, mask, code)
        S = shallow(u, n, s1)
        tied = mask & ~np.isin(code, list(S))
        arms = {"zero": np.zeros_like(d, dtype=np.int8), "own": np.where(tied, d, 0).astype(np.int8),
                "tied2": np.where(tied, 2, 0).astype(np.int8), "tied3": np.where(tied, 3, 0).astype(np.int8)}
        for k, v in arms.items():
            np.savez(OUT / "assign" / f"{r}_{k}.npz", depth=v)
        meta[r] = {"shallow_codes": len(S), "tied_positions": int(tied.sum()), "dem_positions": int(mask.sum()),
                   "tied_depth_shares": [float((d[tied] == k).mean()) for k in (1, 2, 3)]}
    (OUT / "assign" / "assign.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1))


def cmd_force_read(_a):
    mask, _ = dem_codes()
    res = {"seeds": {}}
    ok = True
    for r in SEEDS:
        base = np.load(READ1 / "e1_fp32" / f"e1_{r}" / "checkpoint-3300" / "tokens_router.npz")
        lm = base["label_mod"]
        tgt = lm == DEM
        P = {k: np.load(OUT / "passes" / f"{r}_ma6_{k}" / "checkpoint-3300" / "tokens_assign.npz") for k in ARMS}
        A = {k: np.load(OUT / "assign" / f"{r}_{k}.npz")["depth"] for k in ARMS}
        ce = {k: P[k]["ce"].astype(np.float64) for k in ARMS}
        depth_ok = {k: bool((P[k]["depth"][A[k] > 0] == A[k][A[k] > 0]).all()) for k in ARMS}
        ctrl = {"own_equals_zero": bool(np.array_equal(P["own"]["ce"], P["zero"]["ce"])),
                "zero_vs_router_dem": float(ce["zero"][tgt].mean() - base["ce"].astype(np.float64)[tgt].mean()),
                "depths_as_assigned": depth_ok}
        cok = ctrl["own_equals_zero"] and abs(ctrl["zero_vs_router_dem"]) <= 1e-4 and all(depth_ok.values())
        ok &= cok
        dem = {k: float(ce[k][tgt].mean()) for k in ARMS}
        other = {k: {m: float(ce[k][lm == m].mean() - ce["zero"][lm == m].mean()) for m in (1, 2, 3, 5, 6)
                     if (lm == m).any()} for k in ("tied2", "tied3")}
        passes = {k: float(P[k]["depth"][mask].mean()) for k in ARMS}
        res["seeds"][r] = {"control": ctrl, "control_pass": cok, "dem_ce": dem,
                           "d_dem_ce": {k: dem[k] - dem["zero"] for k in ("tied2", "tied3")},
                           "dem_mean_passes": passes, "other_slots_d_ce": other}
    ds = [abs(res["seeds"][r]["d_dem_ce"][k]) for r in SEEDS for k in ("tied2", "tied3")]
    if not ok:
        v = "void (forcing control)"
    elif max(ds) <= 0.01:
        v = "cheap"
    elif max(ds) >= 0.03:
        v = "costly"
    else:
        v = "between"
    res["verdict"], res["ran"] = v, time.strftime("%F %T")
    (OUT / "force.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("ties", "tokenizer", "assign", "force_read"):
        sp.add_parser(c)
    a = ap.parse_args()
    return {"ties": cmd_ties, "tokenizer": cmd_tokenizer, "assign": cmd_assign, "force_read": cmd_force_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
