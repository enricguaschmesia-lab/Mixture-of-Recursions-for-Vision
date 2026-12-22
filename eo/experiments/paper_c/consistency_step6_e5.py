"""Paper C consistency, Step 6's 6.8, E5 (the 784-token map): precheck X-a, the ceiling (the step plan's 6.8). a2seg env.

    python consistency_step6_e5.py xa --level 1|2|3 --expect-gpu "TITAN V" [--limit N]   one level, one process
    python consistency_step6_e5.py report                                               the table and the verdict (CPU)

X-a passes the true maps of all 3,389 test crops of the 5% root through c4375_224 (frozen long_C_c4375_224: 784 codes a
map) by 1.2's path, render -> encode -> decode -> the level's classes, and scores them on the read's pixels (labelled at
L3), per scene with the read's bootstrap, against the universal tokenizer's stored floor (6.4's maps/floor) scored by the
same code. It imports consistency_step6_explore.py's P-b scoring and edits nothing.

GATES, each with a control that must fail:
    floor    the stored universal floor scored here equals G3's miou_all within 1e-6 (control: the floor one crop over)
    subset   the 1,953 in_60 crops, in 1.2's order and batches, reproduce 1.2's c4375_224 ceiling and every class within
             1e-6 (control: the maps rendered with a shifted assignment, decoded with the right one)
    next     the 3,389 crops' maps scored against the next crop's truth read below 0.5 (the plan's control)
RULE (6.8): L3's gain over the floor, all 3,389 crops, point value: under 2 points, E5 is not worth its cost.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consistency_step6_explore as X  # noqa: E402

R = X.R
ARM = "c4375_224"
OUT = X.STEP6 / "e5" / "xa"
BAR = 0.02
TOL = 1e-6


def ciou(cm: np.ndarray) -> list:
    cm = cm.sum(0).astype(np.float64)
    tp = np.diag(cm)
    return (tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)).tolist()


def cmd_xa(a) -> int:
    import torch
    import mm5b_checks as MC
    import mm5b_root as MR
    from eo.maps import frozen, palette as PAL
    from eo.maps.tokenizers import run_fixed
    lv = a.level
    gpu = MR.expect_gpu(a.expect_gpu)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    mt = frozen.load(ARM, "cuda")
    rule = mt.frozen["rule"]
    assert mt.frozen["tokens"] == 784, mt.frozen
    views = R.test_views()
    pos = R.positions(False, views, "all")
    N = a.limit or len(pos)
    scene, names = R.scene_index(views, pos)
    scene = scene[:N]
    W, S, n = R.boot_weights(len(names)), len(names), R.NCLS[lv]
    asg = MC.palette_assign(f"L{lv}")
    t = np.asarray(np.load(X.READ / "labels" / f"truth_L{lv}.npy", mmap_mode="r")[:N])
    t3 = np.asarray(np.load(X.READ / "labels" / "truth_L3.npy", mmap_mode="r")[:N])
    lab = np.where(t3 > 0, t, 0).astype(np.uint8)
    floor = np.asarray(np.load(X.READ / "maps" / "floor" / f"L{lv}.npy", mmap_mode="r")[:N])
    secs = {"encode": 0.0, "decode": 0.0, "maps": 0}

    def through(labels, assign):
        """1.2's path, 32 maps at a time: (codes, classes)."""
        cs, out = [], []
        for s in range(0, len(labels), 32):
            torch.cuda.synchronize(); t0 = time.time()
            x = PAL.render(torch.as_tensor(labels[s:s + 32], device="cuda"), assign, mt.input_size, PAL.UNIVERSAL)
            c = run_fixed(mt.encode, x, mt.batch).reshape(len(x), -1).cpu().numpy()
            t1 = time.time()
            out.append(MR.decode_chunk(mt, c, asg, rule).to(torch.uint8).cpu().numpy())
            secs["encode"] += t1 - t0; secs["decode"] += time.time() - t1; secs["maps"] += len(x)
            cs.append(c)
        return np.concatenate(cs), np.concatenate(out)

    gates = {}
    # ---- subset: 1.2's 1,953 crops, its order and batches
    sel = np.flatnonzero(views.in_60.to_numpy()[:N])
    _, ps = through(t[sel], asg)
    _, pw = through(t[sel], MR.shifted_assignment(asg))
    want = json.loads((MC.OUT / "ceiling.json").read_text())["levels"][f"L{lv}"][ARM]
    cs = X.cms_t(t[sel], ps, scene[sel], S, n)
    got, gc = float(R.miou(cs.sum(0))), ciou(cs)
    bad = float(R.miou(X.cms_t(t[sel], pw, scene[sel], S, n).sum(0)))
    dmax = max(abs(g - w) for g, w in zip(gc, want["per_class"].values()))
    gates["subset"] = {"crops": len(sel), "here": got, "1.2": want["ceiling"], "max_class_diff": dmax, "control_shifted": bad,
                       "ok": bool(abs(got - want["ceiling"]) <= TOL and dmax <= TOL and abs(bad - want["ceiling"]) > TOL)}
    print(json.dumps(gates, indent=1), flush=True)
    # ---- all 3,389
    codes, pred = through(t, asg)
    cm, cmf = X.cms_t(lab, pred, scene, S, n), X.cms_t(lab, floor, scene, S, n)
    c, f = R.miou_stat(cm, W), R.miou_stat(cmf, W)
    g3 = json.loads((X.READ / "gate" / "G3.json").read_text())["levels"][str(lv)]["miou_all"]
    fbad = float(R.miou(X.cms_t(lab, np.roll(floor, 1, axis=0), scene, S, n).sum(0)))
    gates["floor"] = {"here": f[0], "g3": g3, "control_next_crop": fbad,
                      "ok": bool(abs(f[0] - g3) <= TOL and abs(fbad - g3) > TOL)}
    nx = float(R.miou(X.cms_t(lab, np.roll(pred, 1, axis=0), scene, S, n).sum(0)))
    gates["next"] = {"miou": nx, "ok": bool(nx < 0.5)}
    rec = {**X.stamp(), "code_sha256": X.sha(Path(__file__)), "explore_sha256": X.sha(Path(X.__file__)), "gpu": gpu,
           "tokenizer": mt.frozen, "level": lv, "limit": a.limit, "crops": N, "gates": gates,
           "ceiling": {"point": c[0], "ci": R.interval(c[1])}, "floor": {"point": f[0], "ci": R.interval(f[1])},
           "gain": {"point": c[0] - f[0], "ci": R.interval(c[1] - f[1])},
           "class_ceiling": ciou(cm), "class_floor": ciou(cmf),
           "pixel_acc": {"ceiling": float(np.trace(cm.sum(0)) / cm.sum()), "floor": float(np.trace(cmf.sum(0)) / cmf.sum())},
           "distinct_codes": int(len(np.unique(codes))),
           "ms_per_map": {k: 1000 * secs[k] / secs["maps"] for k in ("encode", "decode")}}
    print(json.dumps({k: rec[k] for k in ("gates", "ceiling", "floor", "gain", "ms_per_map")}, indent=1), flush=True)
    if a.limit:
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"ceiling784_L{lv}.npy", pred)
    np.save(OUT / f"codes784_L{lv}.npy", codes.astype(np.uint16))
    np.savez(OUT / f"cms_L{lv}.npz", ceiling=cm, floor=cmf, scenes=np.asarray(names))
    (OUT / f"L{lv}.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"wrote {OUT / f'L{lv}.json'}", flush=True)
    return 0


def cmd_report(a) -> int:
    u = {lv: json.loads((OUT / f"L{lv}.json").read_text()) for lv in R.LEVELS}
    ok = all(g["ok"] for r in u.values() for g in r["gates"].values())
    gain = u[3]["gain"]["point"]
    verdict = "NOT READ: a gate failed" if not ok else (
        "passes: X-b may run" if gain >= BAR else "E5 is not worth its cost: stop")
    pct = X.pct
    md = ["# 6.8 E5, X-a: the ceiling of the 784-token map tokenizer (c4375_224) on the 3,389 test crops", "",
          f"Units: {'; '.join('L%d %s' % (lv, r_['when']) for lv, r_ in u.items())}; "
          f"{u[3]['gpu']}; code {u[3]['code_sha256'][:12]}.", "",
          f"**L3 gains {100 * gain:+.2f} points (bar {100 * BAR:.0f}). Every gate and control: {ok}. Verdict: {verdict}.**", "",
          "| level | 196 codes (universal, stored) | 784 codes | gain | next crop (< 50) | in_60 subset, here / 1.2 |",
          "|---|---|---|---|---|---|"]
    for lv, r_ in u.items():
        g, s = r_["gain"], r_["gates"]["subset"]
        md.append(f"| L{lv} | {pct(r_['floor']['point'])} | {pct(r_['ceiling']['point'])} "
                  f"[{pct(r_['ceiling']['ci'][0])}, {pct(r_['ceiling']['ci'][1])}] | {100 * g['point']:+.2f} "
                  f"[{100 * g['ci'][0]:+.2f}, {100 * g['ci'][1]:+.2f}] | {pct(r_['gates']['next']['miou'])} | "
                  f"{100 * s['here']:.4f} / {100 * s['1.2']:.4f} |")
    for lv, r_ in u.items():
        md += ["", f"| L{lv} class | 196 | 784 | gain |", "|---|---|---|---|"]
        md += [f"| {nm} | {pct(x)} | {pct(y)} | {100 * (y - x):+.1f} |"
               for nm, x, y in zip(X.NAMES[lv], r_["class_floor"], r_["class_ceiling"])]
    md += ["", f"Time a map on this card: encode {u[3]['ms_per_map']['encode']:.1f} ms, decode "
           f"{u[3]['ms_per_map']['decode']:.1f} ms (L3).", "", "## Gates", "", "```",
           json.dumps({f"L{lv}": r_["gates"] for lv, r_ in u.items()}, indent=1), "```"]
    (OUT / "xa.json").write_text(json.dumps({"ok": ok, "gain_L3": gain, "bar": BAR, "verdict": verdict, "levels": u}, indent=1, default=str))
    (OUT / "xa.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:14]), flush=True)
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("xa")
    p.add_argument("--level", type=int, required=True, choices=(1, 2, 3))
    p.add_argument("--expect-gpu", required=True)
    p.add_argument("--limit", type=int, default=0, help="a test: the first N crops; nothing written, gates not meaningful")
    sub.add_parser("report")
    a = ap.parse_args()
    return {"xa": cmd_xa, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
