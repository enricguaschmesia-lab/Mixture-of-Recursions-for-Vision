"""Paper C consistency, Step 6's 6.6: two diagnostics of MM-5B's gap to HieraRS, on the CPU, from 6.4's stored maps.

D1  recall by segment size. Each labelled truth pixel (all 3,389 test crops, at L3 and at L1) gets the area of its
    8-connected same-class segment, binned in token cells of 256 px (< 1/4, 1/4-1, 1-4, 4-16, 16-64, >= 64 cells), and
    its Euclidean distance to the nearest pixel of another class (void counted as its own class), binned in px
    ([1, 2), [2, 4), [4, 8), [8, 16), [16, 32), >= 32; half a cell is 8 px). Recall per bin (the share of the bin's truth
    pixels the decision gets right), each bin's share of the decision's wrong pixels, and the same per class.
    Decisions: P-dir's per-pixel vote over the K = 8 samples (the read's own vote), dir3 at L3 and dir1 at L1, for S'
    (s5_42, s5_43) and S (s42, s43). References on the same bins: the floor (the true maps through the map tokenizer)
    and the cell-majority map (each 16 x 16 cell given its majority labelled truth class, ties to the lower class).
D2  bare land's confusion (L1 class 4, L3 class 18): its row, its column, its pixels and recall per scene, its
    segment sizes, and the floor's bare-land IoU against the other classes'.

Gates, each with a control (the plan, 6.6):
    DG1  each model's per-scene confusion from these votes equals the read's read_all_cms.npz (dir, L1 and L3) exactly;
         control: the L3 votes moved by one crop differ
    DG2  every measure's bin counts sum to each class's labelled pixels (the read's class_pixels)
    DG3  the truth as decision reads recall 1 in every bin
    DG4  the cell-majority map's recall in the smallest area bin is at least 0.3 below its recall in the largest
    DG5  the model's L3 votes taken from the next crop read below the model in the largest area bin

    a2seg env (numpy, scipy, pandas):  python consistency_step6_diag.py [--crops N]   (N: the first N crops, a test)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consistency_step6_read as R  # noqa: E402

READ = R.OUT                                            # step6/read: the maps, labels and the read's records
OUT = READ.parent / "diag"
MODELS = ("s5_42", "s5_43", "s42", "s43")
GROUPS = {"S'": ("s5_42", "s5_43"), "S": ("s42", "s43")}
LV = (3, 1)
PATH_OF = {3: "dir3", 1: "dir1"}
CELL = 16
AREA_EDGES = np.array([64, 256, 1024, 4096, 16384])     # px; 256 px = one token cell
AREA_NAMES = ["<1/4 cell", "1/4-1", "1-4", "4-16", "16-64", ">=64 cells"]
DIST_EDGES = np.array([2.0, 4.0, 8.0, 16.0, 32.0])     # px
DIST_NAMES = ["[1,2) px", "[2,4)", "[4,8)", "[8,16)", "[16,32)", ">=32 px"]
NB = 6
NAMES = {1: ["vegetation", "water", "man-made", "bare land"],
         3: ["paddy field", "other field", "forest", "natural meadow", "artificial meadow", "river", "lake", "pond",
             "factory/storage/commercial", "urban residential", "rural residential", "stadium", "park/square", "road",
             "overpass", "railway station", "airport", "bare land"]}
BARE = {1: 4, 3: 18}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def measures(t: np.ndarray, n: int) -> tuple:
    """Per pixel of one truth crop: (area bin, distance bin), 255 on unlabelled pixels."""
    ab = np.full(t.shape, 255, np.uint8)
    db = np.full(t.shape, 255, np.uint8)
    st = np.ones((3, 3), bool)
    for c in range(1, n + 1):
        m = t == c
        if not m.any():
            continue
        lab_, nseg = ndimage.label(m, structure=st)
        area = np.bincount(lab_.ravel(), minlength=nseg + 1)
        ab[m] = np.searchsorted(AREA_EDGES, area[lab_[m]], side="right")
        d = ndimage.distance_transform_edt(m)            # distance to the nearest pixel that is not c (void too)
        db[m] = np.searchsorted(DIST_EDGES, d[m], side="right")
    return ab, db


def cell_majority(t: np.ndarray, n: int) -> np.ndarray:
    """Each 16 x 16 cell given its majority labelled class (ties to the lower class; 0 if the cell has none)."""
    h, w = t.shape
    c = t.reshape(h // CELL, CELL, w // CELL, CELL).transpose(0, 2, 1, 3).reshape(h // CELL, w // CELL, -1)
    cnt = np.stack([(c == k).sum(-1) for k in range(1, n + 1)], -1)
    maj = np.where(cnt.max(-1) > 0, cnt.argmax(-1) + 1, 0).astype(np.uint8)
    return np.repeat(np.repeat(maj, CELL, 0), CELL, 1)


class Acc:
    """Per (scene, truth class, area bin, distance bin): labelled pixels and correct ones; and per-scene confusions."""

    def __init__(self, S: int, n: int):
        self.S, self.n = S, n
        self.den = np.zeros(S * n * NB * NB, np.int64)
        self.num = np.zeros(S * n * NB * NB, np.int64)
        self.cm = np.zeros((S, n, n), np.int64)

    def add(self, s: int, t: np.ndarray, p: np.ndarray, ab: np.ndarray, db: np.ndarray, m: np.ndarray) -> None:
        tc = t[m].astype(np.int64) - 1
        idx = ((s * self.n + tc) * NB + ab[m]) * NB + db[m]
        L = self.den.size
        self.den += np.bincount(idx, minlength=L)
        ok = p[m] == t[m]
        self.num += np.bincount(idx[ok], minlength=L)
        pc = p[m].astype(np.int64) - 1
        good = pc >= 0                                    # a 0 (cell-majority on an empty cell) never matches
        self.cm[s] += np.bincount(tc[good] * self.n + pc[good], minlength=self.n * self.n).reshape(self.n, self.n)

    def table(self) -> tuple:
        sh = (self.S, self.n, NB, NB)
        return self.den.reshape(sh), self.num.reshape(sh)


def recall_by(den: np.ndarray, num: np.ndarray, axis: str, W: np.ndarray | None = None) -> dict:
    """Pooled over classes: recall and error share per bin of one measure (axis 'area' or 'dist')."""
    keep = 3 if axis == "area" else 2                      # sum out the other measure
    d = den.sum(axis=(1, keep))                           # (S, NB)
    k = num.sum(axis=(1, keep))
    err = d - k
    out = {"pixels": d.sum(0).tolist(), "recall": (k.sum(0) / np.maximum(d.sum(0), 1)).tolist(),
           "error_share": (err.sum(0) / max(err.sum(), 1)).tolist()}
    return out


def boot_recall(dens: list, nums: list, axis: str, W: np.ndarray) -> list:
    """The mean over models of each bin's pooled recall, with its scene-bootstrap 95% interval (shared W)."""
    keep = 3 if axis == "area" else 2
    reps, pts = [], []
    for den, num in zip(dens, nums):
        d = den.sum(axis=(1, keep)).astype(np.float64)
        k = num.sum(axis=(1, keep)).astype(np.float64)
        pts.append(k.sum(0) / np.maximum(d.sum(0), 1))
        wd = W @ d
        with np.errstate(invalid="ignore", divide="ignore"):
            reps.append(np.where(wd > 0, (W @ k) / wd, np.nan))   # a replicate with no pixel in a bin is left out
    pt, rp = np.mean(pts, 0), np.mean(reps, 0)
    return [{"point": float(pt[b]), "ci": [float(np.nanpercentile(rp[:, b], 2.5)), float(np.nanpercentile(rp[:, b], 97.5))],
             "replicates_used": int(np.isfinite(rp[:, b]).sum())} for b in range(NB)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crops", type=int, default=0, help="the first N crops only (a test; no gate is recorded)")
    a = ap.parse_args()
    t0 = time.time()
    views = R.test_views()
    pos = R.positions(False, views, "all")
    scene, names = R.scene_index(views, pos)
    S, N = len(names), len(pos)
    if a.crops:
        N = a.crops
    W = R.boot_weights(S)
    rd = json.loads((READ / "read_all.json").read_text())
    cms = np.load(READ / "read_all_cms.npz")
    truth = {lv: np.load(READ / "labels" / f"truth_L{lv}.npy", mmap_mode="r") for lv in LV}
    floor = {lv: np.load(READ / "maps" / "floor" / f"L{lv}.npy", mmap_mode="r") for lv in LV}
    maps = {(m, lv): np.load(READ / "maps" / m / f"{PATH_OF[lv]}_L{lv}.npy", mmap_mode="r") for m in MODELS for lv in LV}
    preds = list(MODELS) + ["floor", "cellmaj", "truth", "shift_s5_42"]
    acc = {(p, lv): Acc(S, R.NCLS[lv]) for p in preds for lv in LV}
    prev = {}                                              # the previous crop's s5_42 votes (for the shift control)
    for i in range(N):
        s = int(scene[i])
        m3 = np.asarray(truth[3][i]) > 0                  # the read's labelled mask, at every level
        for lv in LV:
            n = R.NCLS[lv]
            t = np.asarray(truth[lv][i])
            ab, db = measures(t, n)
            votes = {mo: R.vote(np.asarray(maps[(mo, lv)][i]), n) for mo in MODELS}
            dec = dict(votes)
            dec["floor"] = np.asarray(floor[lv][i])
            dec["cellmaj"] = cell_majority(t, n)
            dec["truth"] = t
            for p, x in dec.items():
                acc[(p, lv)].add(s, t, x, ab, db, m3)
            # control: crop i's truth scored against crop i+1's votes (here: crop i-1's truth against crop i's)
            if i > 0:
                tp, abp, dbp, mp, sp = prev[lv]
                acc[("shift_s5_42", lv)].add(sp, tp, votes["s5_42"], abp, dbp, mp)
            prev[lv] = (t, ab, db, m3, s)
        if i % 250 == 0:
            print(f"{i}/{N} crops, {time.time() - t0:.0f} s", flush=True)
    for lv in LV:                                          # wrap: the last crop against the first crop's votes
        tp, abp, dbp, mp, sp = prev[lv]
        v0 = R.vote(np.asarray(maps[("s5_42", lv)][0]), R.NCLS[lv])
        acc[("shift_s5_42", lv)].add(sp, tp, v0, abp, dbp, mp)

    res = {"when": R.now(), "code_sha256": sha(Path(__file__)), "read_code_sha256": R.code_sha(), "crops": N,
           "scenes": S, "boot": R.BOOT, "area_bins": AREA_NAMES, "dist_bins": DIST_NAMES, "levels": {}}
    gates = {}
    for lv in LV:
        n = R.NCLS[lv]
        L = {"recall": {}, "per_class": {}, "large_far": {}}
        tabs = {p: acc[(p, lv)].table() for p in preds}
        for p in preds:
            den, num = tabs[p]
            L["recall"][p] = {"area": recall_by(den, num, "area"), "dist": recall_by(den, num, "dist")}
            # large and far: segments >= 16 cells (area bins 4, 5) and >= 8 px from another class (dist bins 3-5)
            lf_d, lf_k = den[:, :, 4:, 3:].sum(), num[:, :, 4:, 3:].sum()
            err = (den - num).sum()
            L["large_far"][p] = {"pixels": int(lf_d), "recall": float(lf_k / max(lf_d, 1)),
                                 "error_share": float((lf_d - lf_k) / max(err, 1)),
                                 "pixel_share": float(lf_d / max(den.sum(), 1))}
            L["per_class"][p] = {"pixels_area": den.sum(axis=(0, 3)).tolist(),
                                 "recall_area": (num.sum(axis=(0, 3)) / np.maximum(den.sum(axis=(0, 3)), 1)).tolist(),
                                 "recall": (num.sum(axis=(0, 2, 3)) / np.maximum(den.sum(axis=(0, 2, 3)), 1)).tolist()}
        for g, ms in GROUPS.items():
            for axis in ("area", "dist"):
                L["recall"].setdefault(f"mean {g}", {})[axis] = boot_recall(
                    [tabs[m][0] for m in ms], [tabs[m][1] for m in ms], axis, W)
        # D2: bare land
        b = BARE[lv] - 1
        bl = {}
        for p in list(MODELS) + ["floor"]:
            cm = acc[(p, lv)].cm.sum(0).astype(np.float64)
            row, col = cm[b], cm[:, b]
            iou = np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1) - np.diag(cm), 1)
            bl[p] = {"row": (row / max(row.sum(), 1)).tolist(), "column": (col / max(col.sum(), 1)).tolist(),
                     "predicted_pixels": float(col.sum()), "iou": iou.tolist()}
        den_m, num_m = tabs["s5_42"]
        per_scene_px = den_m[:, b].sum(axis=(1, 2))
        rec_scene = {m: (tabs[m][1][:, b].sum(axis=(1, 2)) / np.maximum(per_scene_px, 1)).tolist() for m in MODELS}
        bl["per_scene"] = {"scene": names, "pixels": per_scene_px.tolist(), "recall": rec_scene}
        bl["area_pixels"] = den_m[:, b].sum(axis=(0, 2)).tolist()
        bl["dist_pixels"] = den_m[:, b].sum(axis=(0, 1)).tolist()
        L["bare_land"] = bl
        res["levels"][str(lv)] = L
        if a.crops:
            continue
        # gates
        g = {}
        key = "dir"
        g["DG1"] = {m: bool(np.array_equal(acc[(m, lv)].cm.astype(np.float64), cms[f"{m}__{key}_{lv}"])) for m in MODELS}
        g["DG1_control_shift_differs"] = bool(not np.array_equal(acc[("shift_s5_42", lv)].cm.astype(np.float64),
                                                                 cms[f"s5_42__{key}_{lv}"]))
        want = np.asarray(rd["gap"]["class_pixels"][str(lv)])
        den_t = tabs["truth"][0]
        g["DG2"] = bool(np.array_equal(den_t.sum(axis=(0, 2, 3)), want) and
                        all(np.array_equal(tabs[p][0], den_t) for p in preds))
        rt = L["recall"]["truth"]
        g["DG3"] = bool(all(abs(x - 1.0) < 1e-12 for ax in ("area", "dist") for x, d in
                            zip(rt[ax]["recall"], rt[ax]["pixels"]) if d > 0))
        ca = L["recall"]["cellmaj"]["area"]["recall"]
        g["DG4"] = {"smallest": ca[0], "largest": ca[-1], "ok": bool(ca[-1] - ca[0] >= 0.3)}
        sh, mo = L["recall"]["shift_s5_42"]["area"]["recall"][-1], L["recall"]["s5_42"]["area"]["recall"][-1]
        g["DG5"] = {"shift_largest": sh, "model_largest": mo, "ok": bool(sh < mo)}
        g["ok"] = bool(all(g["DG1"].values()) and g["DG1_control_shift_differs"] and g["DG2"] and g["DG3"]
                       and g["DG4"]["ok"] and g["DG5"]["ok"])
        gates[str(lv)] = g
    res["gates"] = gates
    res["ok"] = bool(gates and all(g["ok"] for g in gates.values()))
    res["seconds"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if not a.crops else f"_test{a.crops}"
    (OUT / f"diag{tag}.json").write_text(json.dumps(res, indent=1, default=str))
    write_md(OUT / f"diag{tag}.md", res)
    print(json.dumps({"gates": gates, "ok": res["ok"], "seconds": res["seconds"]}, default=str), flush=True)
    return 0 if (res["ok"] or a.crops) else 1


def write_md(path: Path, res: dict) -> None:
    def pct(x):
        return f"{100 * x:.1f}"

    L_ = [f"# Paper C, Step 6's 6.6: two diagnostics of the gap ({res['crops']} crops, {res['scenes']} scenes)", "",
          f"{res['when']}; code {res['code_sha256'][:12]}; read code {res['read_code_sha256'][:12]}; gates ok: "
          f"{res['ok']}.", "", "Recall (x100) is the share of a bin's labelled truth pixels the decision gets right; "
          "'err' is the bin's share of the decision's wrong pixels. Means are over the two seeds, with a 95% "
          "scene-bootstrap interval.", ""]
    for lv, L in res["levels"].items():
        for axis, bins in (("area", res["area_bins"]), ("dist", res["dist_bins"])):
            L_ += [f"## L{lv}: recall by segment {'area (token cells of 256 px)' if axis == 'area' else 'distance to another class'}",
                   "", "| decision | " + " | ".join(bins) + " |", "|---|" + "---|" * len(bins)]
            px = L["recall"]["truth"][axis]["pixels"]
            L_.append("| labelled pixels (M) | " + " | ".join(f"{x / 1e6:.2f}" for x in px) + " |")
            for g in ("S'", "S"):
                r = L["recall"][f"mean {g}"][axis]
                L_.append(f"| {g} (mean) | " + " | ".join(f"{pct(x['point'])} [{pct(x['ci'][0])}, {pct(x['ci'][1])}]"
                                                         for x in r) + " |")
            for p in MODELS + ("floor", "cellmaj", "shift_s5_42"):
                r = L["recall"][p][axis]
                L_.append(f"| {p} | " + " | ".join(pct(x) for x in r["recall"]) + " |")
            for p in ("s5_42", "s42"):
                r = L["recall"][p][axis]
                L_.append(f"| err share, {p} | " + " | ".join(pct(x) for x in r["error_share"]) + " |")
            L_.append("")
        L_ += [f"## L{lv}: large and far (segments >= 16 cells, >= 8 px from another class)", "",
               "| decision | share of labelled pixels | recall | share of wrong pixels |", "|---|---|---|---|"]
        for p in MODELS + ("floor", "cellmaj"):
            x = L["large_far"][p]
            L_.append(f"| {p} | {pct(x['pixel_share'])} | {pct(x['recall'])} | {pct(x['error_share'])} |")
        L_ += ["", f"## L{lv}: each class's recall by segment area (x100), S' s42", "",
               "| class | pixels (M) | all | " + " | ".join(res["area_bins"]) + " |", "|---|---|---|" + "---|" * NB]
        pc = L["per_class"]["s5_42"]
        cm_ = L["per_class"]["cellmaj"]
        for c, nm in enumerate(NAMES[int(lv)]):
            pxa = pc["pixels_area"][c]
            cells = " | ".join("" if pxa[b] < 1000 else f"{pct(pc['recall_area'][c][b])} ({pct(cm_['recall_area'][c][b])})"
                               for b in range(NB))
            L_.append(f"| {nm} | {sum(pxa) / 1e6:.2f} | {pct(pc['recall'][c])} | {cells} |")
        L_ += ["", "(in brackets: the cell-majority map's recall; a bin under 1,000 px is left empty)", ""]
        bl = L["bare_land"]
        b = BARE[int(lv)] - 1
        L_ += [f"## L{lv}: bare land", "", "| decision | IoU | recall | its truth pixels go to (top 3) | "
               "its predicted pixels are truly (top 3) | predicted pixels (M) |", "|---|---|---|---|---|---|"]
        for p in MODELS + ("floor",):
            x = bl[p]
            top = lambda v: ", ".join(f"{NAMES[int(lv)][j]} {pct(v[j])}" for j in np.argsort(v)[::-1][:3])  # noqa: E731
            L_.append(f"| {p} | {pct(x['iou'][b])} | {pct(x['row'][b])} | {top(x['row'])} | {top(x['column'])} | "
                      f"{x['predicted_pixels'] / 1e6:.3f} |")
        ps = bl["per_scene"]
        order = np.argsort(ps["pixels"])[::-1]
        tot = sum(ps["pixels"])
        L_ += ["", f"Bare land per scene ({tot / 1e6:.2f} M px): " + "; ".join(
            f"{ps['scene'][j]} {ps['pixels'][j] / 1e6:.2f} M (recall S' s42 {pct(ps['recall']['s5_42'][j])})"
            for j in order[:6] if ps["pixels"][j] > 0), "",
               "Bare land by segment area (M px): " + ", ".join(f"{nm} {x / 1e6:.2f}" for nm, x in
                                                                 zip(res["area_bins"], bl["area_pixels"])), "",
               "Floor IoU per class: " + ", ".join(f"{nm} {pct(x)}" for nm, x in
                                                   zip(NAMES[int(lv)], bl["floor"]["iou"])), ""]
    L_ += ["## Gates", "", "```", json.dumps(res["gates"], indent=1, default=str), "```", ""]
    path.write_text("\n".join(L_))


if __name__ == "__main__":
    sys.exit(main())
