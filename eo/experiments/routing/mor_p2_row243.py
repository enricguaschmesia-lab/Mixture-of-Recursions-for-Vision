"""Paper C, MoR, meeting point 2, step 1: PASTIS-7 row 243. Are the dates the learned router sends whole to one depth
cloudy? (`a2seg` env, CPU; reads GEO-Bench-2's pinned PASTIS tortilla and M-A1/M-A4b's router captures.)

Written 2026-12-17 16:15 CET (by `date`), before any pixel of row 243 was looked at (docs plans/paper_c_mor_analyses.md
§6.2, step 1). Descriptive: it decides nothing. It says whether step 2's labelled test is worth its cost.

ROW. Row 243 of Read-1's PASTIS-7 evaluation set (SegDataset task pastis, frames p7, split val, arm b4375_224; 482
rows): view 11883, sample_idx 1698, sample_id 30095, y0 = x0 = 0, size 128, k = 0 (no dihedral). Its 7 frames are the
patch's dates t = 0, 6, 13, 19, 26, 32, 39 (inputs.parquet): 2018-09-20, 2018-11-04, 2019-02-12, 2019-03-29,
2019-06-07, 2019-07-12, 2019-08-31. M-A4b numbers them 1-7 in sequence order.
GATE G1 (the row is the one the captures hold): the S2L2A ids of capture row 243 (A42, checkpoint-3300, fp32), block
by block, minus the stored S2L2A_tok224 tokens of the view's 7 input rows are ONE constant (the vocabulary offset).
Control: the same against row 244's stored tokens must not be constant.

CLOUD SCORE, per date, fixed before looking. PASTIS S2 is 10 bands (B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12) in DN =
reflectance x 10,000. A pixel is "bright-white" iff B2 >= 1,800 and mean(B2, B3, B4) >= 2,000 and
max(B2, B3, B4) / min(B2, B3, B4) <= 1.3 (bright and grey: cloud, haze or snow; bare soil fails the blue test).
cloud_share = share of bright-white pixels; also the mean visible brightness and, as uniformity, the spatial SD of
each band over the 128 x 128 patch divided by the patch's median SD over all of its dates (low = featureless).
The same numbers are given for every one of the patch's dates, so the 7 frames are read against the series.

DEPTHS. Mean depth per date block on row 243, for A42, A43 and R42 at 990, 1980 and 3300 (fp32 captures), and the
share of the block at its most common depth.

Outputs: /data/enric/reports/paper_c/mor_point2/row243/{row243.json, row243.png}.

AMENDMENTS (mor-clouds session, 2026-12-17 16:20 CET by `date`, before the first run; no rule changed):
- The "16:15" above is later than mor-clouds' first `date` (16:11:16), so the draft was written before 16:11.
- Figure only: A43's depth at 3300 is drawn as a third row; the capture is loaded once, not once per frame.
"""
from __future__ import annotations

import json
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from eo.geobench import sources as S  # noqa: E402

CAP = Path("/data/enric/reports/paper_c/mor_meeting/captures")
TOK = Path("/data/enric/data/geobench2/pastis/tok")
OUT = Path("/data/enric/reports/paper_c/mor_point2/row243")
ROW, VIEW, SAMPLE_IDX = 243, 11883, 1698
SAVES = (990, 1980, 3300)
MODELS = ("A42", "A43", "R42")
IMAGE_MODS = {1, 2, 3, 4, 5, 6, 10}


def cut_rows(z):
    """Rows of a tasks_<set>.npz capture, as in mor_ma4b_examples.cut_rows: depth, ids, mods and image blocks."""
    rows, off = [], 0
    for B, L in z["shapes"]:
        n = int(B) * int(L)
        sl = slice(off, off + n)
        d, m, ids = (z[k][sl].reshape(B, L) for k in ("depth", "modality_ids", "input_ids"))
        for r in range(B):
            blocks, p = [], 0
            for k, g in groupby(m[r].tolist()):
                ln = len(list(g))
                if k in IMAGE_MODS:
                    assert ln == 196, (k, ln)
                    blocks.append((k, p))
                p += ln
            rows.append({"depth": d[r], "ids": ids[r], "blocks": blocks})
        off += n
    assert off == z["depth"].size
    return rows


def blocks_of(model, save, row):
    r = cut_rows(np.load(CAP / model / f"checkpoint-{save}" / "fp32" / "tasks_pastis.npz"))[row]
    assert [k for k, _ in r["blocks"]] == [1] * 7 + [10], r["blocks"]
    return r


def gate_g1(inputs):
    r = blocks_of("A42", 3300, ROW)
    toks = np.load(TOK / "S2L2A_tok224" / "tokens.npy", mmap_mode="r")
    mine = inputs[inputs.view == VIEW].sort_values("t")
    mine = mine[mine.frame.str.startswith("p7")]
    diffs = [np.unique(r["ids"][p:p + 196].astype(np.int64) - np.asarray(toks[int(row)], np.int64))
             for (_, p), row in zip(r["blocks"][:7], mine.row)]
    ok = all(len(d) == 1 for d in diffs) and len({int(d[0]) for d in diffs}) == 1
    other = inputs[(inputs.view == VIEW + 1) & inputs.frame.str.startswith("p7")].sort_values("t")
    cdiffs = [np.unique(r["ids"][p:p + 196].astype(np.int64) - np.asarray(toks[int(row)], np.int64))
              for (_, p), row in zip(r["blocks"][:7], other.row)]
    control_fails = not all(len(d) == 1 for d in cdiffs)
    return {"pass": bool(ok), "offset": int(diffs[0][0]) if ok else None, "control_view": VIEW + 1,
            "control_not_constant": bool(control_fails), "frame_rows": mine.row.tolist(), "t": mine.t.tolist()}


def cloud_numbers(s2):
    b2, b3, b4 = (s2[:, i].astype(np.float64) for i in range(3))
    vis = np.stack([b2, b3, b4])
    bright = (b2 >= 1800) & (vis.mean(0) >= 2000) & (vis.max(0) / np.maximum(vis.min(0), 1) <= 1.3)
    sd = s2.reshape(s2.shape[0], s2.shape[1], -1).astype(np.float64).std(-1)       # (T, 10)
    unif = (sd / np.median(sd, axis=0, keepdims=True)).mean(1)                       # (T,)
    return {"cloud_share": bright.reshape(len(s2), -1).mean(1), "visible_mean": vis.mean(0).reshape(len(s2), -1).mean(1),
            "sd_rel": unif}


def rgb(frame):
    x = frame[[2, 1, 0]].astype(np.float64) / 3000.0
    return np.clip(x.transpose(1, 2, 0), 0, 1) ** (1 / 1.2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = pd.read_parquet(TOK / "inputs.parquet")
    views = pd.read_parquet(TOK / "views.parquet")
    v = views[views.view == VIEW].iloc[0]
    assert int(v.sample_idx) == SAMPLE_IDX and int(v.k) == 0 and int(v["size"]) == 128, v
    g1 = gate_g1(inputs)
    print("G1", g1)
    if not (g1["pass"] and g1["control_not_constant"]):
        sys.exit("G1 failed: the capture row is not view 11883")
    frames = inputs[(inputs.view == VIEW) & inputs.frame.str.startswith("p7")].sort_values("t")
    T7, D7 = frames.t.tolist(), frames.date.tolist()

    s2 = S.pastis_sample(SAMPLE_IDX, ("s2",))["s2"]                                  # (T, 10, 128, 128)
    cn = cloud_numbers(s2)

    depth = {}
    for m in MODELS:
        for s in SAVES:
            r = blocks_of(m, s, ROW)
            per = []
            for b, (_, p) in enumerate(r["blocks"][:7]):
                d = r["depth"][p:p + 196].astype(int)
                vals, cnt = np.unique(d, return_counts=True)
                per.append({"mean": round(float(d.mean()), 3), "mode": int(vals[cnt.argmax()]),
                            "mode_share": round(float(cnt.max() / 196), 3)})
            depth[f"{m}@{s}"] = per

    table = []
    for i, (t, dt) in enumerate(zip(T7, D7)):
        row = {"frame": i + 1, "t": int(t), "date": int(dt), "cloud_share": round(float(cn["cloud_share"][t]), 3),
               "visible_mean": round(float(cn["visible_mean"][t]), 1), "sd_rel": round(float(cn["sd_rel"][t]), 3)}
        for k, per in depth.items():
            row[k] = per[i]["mean"]
        row["A42_time_mean"] = round(float(np.mean([depth[f"A42@{s}"][i]["mean"] for s in SAVES])), 3)
        row["A43_time_mean"] = round(float(np.mean([depth[f"A43@{s}"][i]["mean"] for s in SAVES])), 3)
        table.append(row)
    series = [{"t": int(t), "cloud_share": round(float(c), 3), "visible_mean": round(float(vm), 1),
               "sd_rel": round(float(u), 3)} for t, (c, vm, u) in
              enumerate(zip(cn["cloud_share"], cn["visible_mean"], cn["sd_rel"]))]
    doc = {"row": ROW, "view": VIEW, "sample_idx": SAMPLE_IDX, "sample_id": int(v.sample_id), "gate_G1": g1,
           "frames": table, "depth_detail": depth, "series": series}
    (OUT / "row243.json").write_text(json.dumps(doc, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 7, figsize=(17, 8.2))
    caps = {m: blocks_of(m, 3300, ROW) for m in ("A42", "A43")}
    for i, (t, dt) in enumerate(zip(T7, D7)):
        ax[0, i].imshow(rgb(s2[t]))
        ax[0, i].set_title(f"frame {i + 1}: {str(dt)[:4]}-{str(dt)[4:6]}-{str(dt)[6:]}\n"
                           f"bright-white {table[i]['cloud_share']:.0%}", fontsize=9)
        for j, m in enumerate(("A42", "A43")):
            rc = caps[m]
            ax[1 + j, i].imshow(rc["depth"][rc["blocks"][i][1]:rc["blocks"][i][1] + 196].reshape(14, 14),
                                cmap="Blues", vmin=0.5, vmax=3.2)
            ax[1 + j, i].set_title(f"{m} @3300 {table[i][m + '@3300']:.2f} (time mean "
                                   f"{table[i][m + '_time_mean']:.2f})", fontsize=8)
        for a in ax[:, i]:
            a.set_xticks([]), a.set_yticks([])
    ax[1, 0].set_ylabel("A42 depth @3300", fontsize=9)
    ax[2, 0].set_ylabel("A43 depth @3300", fontsize=9)
    fig.suptitle(f"PASTIS-7 row 243 (sample {int(v.sample_id)}): RGB per frame, and A42's and A43's depth at 3300 "
                 "(light 1, dark 3); time mean over 990/1980/3300", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "row243.png", dpi=110)
    for r in table:
        print(r)


if __name__ == "__main__":
    main()
