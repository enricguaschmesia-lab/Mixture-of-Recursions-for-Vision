"""Meeting of 9 Dec 2026, takeaway 4 (DEM): Q0c, DESCRIPTIVE, written 19:20 before its numbers.

Q0 found DEM's depth map has a position pattern in A43 (and weaker in A42) at the same place in both seeds, and Q0b
that position adds to the token's own code in A43. Is the pattern in the DATA? Per DEM patch position (input frame,
196 cells, 4,416 rows of Read-1's E1 at checkpoint-3300): the entropy of the input code, the share of the commonest
code, the share of tokens equal to their left neighbour, and the mean next-token CE under R42 (the random router: data
difficulty without the learned depth). Read: Pearson r across the 196 cells between each data statistic and A42's /
A43's mean depth map. Control that can fail: the same r against the A43 map with its cells permuted (20 draws).
Output: /data/enric/reports/paper_c/mor_meeting/q0/q0c_dem_position.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from mor_meeting_q0_depth_patterns import blocks, load  # noqa: E402

OUT = Path("/data/enric/reports/paper_c/mor_meeting/q0/q0c_dem_position.json")
DEM = 2


def main():
    b = {r: blocks(load(r, "fp32"), "input") for r in ("A42", "A43", "R42")}
    lab = b["R42"]["label"][:, DEM].astype(np.int64)
    code = np.concatenate([np.full((lab.shape[0], 1), -1), lab[:, :-1]], axis=1)   # the input token at each cell
    ent, top, same_left = np.zeros(196), np.zeros(196), np.zeros(196)
    for j in range(196):
        _, cnt = np.unique(code[:, j], return_counts=True)
        p = cnt / cnt.sum()
        ent[j] = -(p * np.log(p)).sum()
        top[j] = p.max()
        same_left[j] = (code[:, j] == code[:, j - 1]).mean() if j % 14 else np.nan
    ce_r = b["R42"]["ce"][:, DEM].astype(float).mean(0)
    stats = {"code_entropy": ent, "top_code_share": top, "same_as_left": same_left, "ce_next_R42": ce_r}
    maps = {r: b[r]["depth"][:, DEM].astype(float).mean(0) for r in ("A42", "A43")}
    rng = np.random.default_rng(0)
    res = {"cells": 196}
    for r, m in maps.items():
        for k, s in stats.items():
            ok = np.isfinite(s) & (np.arange(196) > 0)
            obs = float(np.corrcoef(m[ok], s[ok])[0, 1])
            null = [float(np.corrcoef(rng.permutation(m[ok]), s[ok])[0, 1]) for _ in range(20)]
            res[f"{r}|{k}"] = {"r": obs, "null_sd": float(np.std(null))}
    res["A42|A43_map_r"] = float(np.corrcoef(maps["A42"][1:], maps["A43"][1:])[0, 1])
    res["stats_range"] = {k: [float(np.nanmin(v[1:])), float(np.nanmax(v[1:]))] for k, v in stats.items()}
    shallow = np.argsort(maps["A43"])[:12]
    res["A43_shallowest_cells_rc"] = [divmod(int(j), 14) for j in shallow]
    res["at_shallowest_vs_rest"] = {k: [float(np.nanmean(v[shallow])), float(np.nanmean(np.delete(v, shallow)))]
                                    for k, v in stats.items()}
    print(json.dumps(res, indent=1))
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
