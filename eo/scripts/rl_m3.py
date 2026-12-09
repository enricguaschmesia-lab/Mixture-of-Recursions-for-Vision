#!/usr/bin/env python
"""Paper C flagship 2, M3: the PASTIS-7 map reads on val (docs/plans/paper_c_rl.md §5, "M3" and "M3's implementation",
written 2026-12-08 before any M3 number). `.venv`; run from M2's twin of code_rl3 (the workstation) or from code_rl3 on
lts4 (the A100 jobs), so that the shared map files are a60e1b7's.

    gen    (one GPU)  a save's K = 8 maps on the TTA root's 3,856 val views (fold 4 x 8 dihedral variants), fp32 with full
                      fp32 matmuls, T 1.0 (or --temperature), seed 0, batch 256, eval_seg's generator after the KV-cache
                      check and its control; decoded in the same process by eo/rl/maps.decode (the frozen b4375_224
                      tokenizer, fp32). Writes <out>/{codes.npy, slot_mass.npy, classmaps.npy, views.json, record.json}.
                      --k0-only: the 482 k = 0 views only (the temperature-matched start). --limit N: the first N views
                      (the cost smoke). --check-codes/--check-maps: gate M3-G7 (A2's stored codes decoded here against
                      A2's stored class maps) before generating.
    tgrid  (one GPU)  item 10's temperature grid on M2's 128 beside training patches (view 0, K = 8, seed 0, fp32,
                      batch 128): the non-void disagreement at each T, and T* by the plan's interpolation rule.
    read   (CPU)      one model's reads from its class maps: K1, K8, K8 corrected (0.25), the full vote (0.5) and its
                      uncorrected form, control C's rule at K8 and full (the seed's start counts), AP, disagreement, the
                      class groups; per-patch confusion matrices to <out>.npz, the numbers to <out>.json.
    rule   (CPU)      the rule (M-A)..(M-D) on the reads of both seeds, with every beside line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(os.environ.get("MOR_EO_CODE") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo" / "scripts"))
sys.path.insert(0, str(REPO / "eo" / "experiments" / "segmentation"))

CONFIG = "eo_seg/s70j_b4375_rl"
TTA_ROOT = Path("/data/enric/data/geobench2_tta")
SEG_ROOT = Path("/data/enric/data/geobench2")
N_VIEWS, N_PATCH, K = 3856, 482, 8
ALPHA_FULL, ALPHA_K8 = 0.5, 0.25                 # p7j196's own chosen powers (7.0j, 7.0j2): the stack 0.5, K8 0.25
M0_RARE7 = [6, 10, 12, 13, 15, 17, 18]           # M0's 7 rarest by val pixel share
PRIOR = Path("/data/enric/reports/a2_seg/step70e/class_prior.json")
T_GRID = (1.00, 0.95, 0.90, 0.85, 0.80)
T_FLOOR = 0.60
T_TARGET = {42: 0.6458811033806604, 43: 0.6431127838217241}   # RL's non-void disagreement, M2's beside decodes
READS = ("k1", "k8", "k8c", "fv", "fvp", "c8", "cfv")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float) + "\n")
    tmp.replace(p)


# ============================================================================== the reads (pure; the gate tests them)
def to_k0(y: np.ndarray, k: int) -> np.ndarray:
    import step70e_votes as VT
    return VT.to_k0(y, k)


def class_counts(stack: np.ndarray, C: int) -> np.ndarray:
    """(M, H, W) class maps -> (C, H, W) int32: how many of the M maps write each class."""
    return np.stack([(stack == c).sum(0, dtype=np.int32) for c in range(C)])


def vote_counts(n: np.ndarray, w=None) -> np.ndarray:
    """eo/eval/seg.vote (w None) or step70e_votes.weighted_vote on counts: argmax_c w_c n_c, a class with no vote never
    wins, ties to the lower class."""
    if w is None:
        return n.argmax(0)
    sc = n.astype(np.float64) * np.asarray(w, np.float64)[:, None, None]
    sc[n == 0] = -1.0
    return sc.argmax(0)


def c_rule(n: np.ndarray, M: int, hit: np.ndarray, fa: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Control C (plan §3.3; M0's implementation): argmax over the reward's scored classes of P(c) hit_c - (1 - P(c))
    fa_c, P = n_c / M, ties to the lower class."""
    P_ = n.astype(np.float64) / M
    dd = P_ * hit[:, None, None] - (1 - P_) * fa[:, None, None]
    dd[~ok] = -np.inf
    return dd.argmax(0)


def c_weights(entries: np.ndarray, ignore):
    """hit, fa and the scored mask at a counts file's entries (V, C, 3): rl_signal.seg_weights, M0's mask."""
    sys.path.insert(0, str(REPO / "eo" / "experiments" / "paper_c"))
    import rl_signal as S
    hit, fa = S.seg_weights(entries, ignore)
    _, _, scored = S.miou(entries, ignore)
    ok = scored & (entries.sum(0).sum(-1) > 0)
    return hit, fa, ok


def ap_levels(pos: np.ndarray, cnt: np.ndarray) -> float:
    """M0's ap_levels (rl_map_signal.py): AP with ties grouped over the score levels, walked from high to low."""
    P_ = pos.sum()
    if P_ == 0:
        return float("nan")
    p, c = pos[::-1].astype(np.float64), cnt[::-1].astype(np.float64)
    keep = c > 0
    tp, n = np.cumsum(p[keep]), np.cumsum(c[keep])
    prec, rec = tp / n, tp / P_
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def class_weights(alpha: float) -> np.ndarray:
    import step70e_votes as VT
    return VT.class_weights(json.loads(PRIOR.read_text()), alpha, 20, 19)


def a2_groups():
    """A2's three groups (7.0j's read): the scored classes by 7.0e's training prior share."""
    from eo.maps import palette as P
    prior = json.loads(PRIOR.read_text())
    names = P.TASKS["pastis"].class_names
    order = sorted([c for c in range(len(names)) if c != 19], key=lambda c: -prior["share"][names[c]])
    return {"5 most common": order[:5], "7 middle": order[5:12], "7 rarest": order[12:]}


def read_maps(maps, vj: dict, labels: np.ndarray, counts_entries=None, k0_only: bool = False, limit=None) -> dict:
    """One model's reads. maps (V, K, H, W) uint8 in each view's frame, vj {view, sample_id, k} (patch-major k = 0..7,
    or all k = 0 with k0_only), labels (N, H, W) of the patches in order. Per-patch matrices of every read, and the AP,
    disagreement and written tallies."""
    from step4_score import per_patch_cm
    C, ig = 20, 19
    ks = np.asarray(vj["k"])
    step = 1 if k0_only else 8
    n = len(ks) // step if limit is None else limit
    if k0_only:
        if (ks != 0).any():
            raise RuntimeError("k0_only maps hold views with k != 0")
    elif not (ks[: n * 8].reshape(n, 8) == np.arange(8)).all():
        raise RuntimeError("the views are not patch-major k = 0..7")
    sids = [str(vj["sample_id"][step * i]) for i in range(n)]
    if labels.shape[0] != n:
        raise RuntimeError(f"{labels.shape[0]} labels for {n} patches")
    w05, w025 = class_weights(ALPHA_FULL), class_weights(ALPHA_K8)
    if counts_entries is not None:
        hit, fa, ok = c_weights(counts_entries, ig)
    reads = ("k1", "k8", "k8c", "c8") if k0_only else READS
    if counts_entries is None:
        reads = tuple(r for r in reads if r not in ("c8", "cfv"))
    preds = {r: np.empty((n,) + labels.shape[1:], np.uint8) for r in reads}
    lv = {8: (np.zeros((C, 9), np.int64), np.zeros((C, 9), np.int64)),
          64: (np.zeros((C, 65), np.int64), np.zeros((C, 65), np.int64))}
    tal = {"valid": 0, "dis8_valid": 0, "dis64_valid": 0, "all": 0, "dis8_all": 0, "dis64_all": 0}
    written8 = np.zeros(C, np.int64)
    true_px = np.zeros(C, np.int64)
    for i in range(n):
        if k0_only:
            s8 = np.asarray(maps[i])
            s64 = None
        else:
            rows = [to_k0(np.asarray(maps[8 * i + k]), k) for k in range(8)]
            s8, s64 = rows[0], np.concatenate(rows)
        if (s8 == ig).any() or s8.max() >= C:
            raise RuntimeError(f"patch {i}: a sample writes the void label or a class >= {C}")
        n8 = class_counts(s8, C)
        preds["k1"][i] = s8[0]
        preds["k8"][i] = vote_counts(n8)
        preds["k8c"][i] = vote_counts(n8, w025)
        if "c8" in preds:
            preds["c8"][i] = c_rule(n8, 8, hit, fa, ok)
        gt = labels[i].astype(np.int64)
        valid = gt != ig
        tal["valid"] += int(valid.sum())
        tal["all"] += int(valid.size)
        d8 = n8.max(0) < 8
        tal["dis8_valid"] += int((d8 & valid).sum())
        tal["dis8_all"] += int(d8.sum())
        nv8 = n8[:, valid]
        written8 += nv8.sum(1, dtype=np.int64)
        true_px += np.bincount(gt[valid], minlength=C)[:C]
        gv = gt[valid]
        for c in range(C):
            lv[8][1][c] += np.bincount(nv8[c], minlength=9)
            lv[8][0][c] += np.bincount(nv8[c][gv == c], minlength=9)
        if s64 is not None:
            n64 = class_counts(s64, C)
            preds["fv"][i] = vote_counts(n64, w05)
            preds["fvp"][i] = vote_counts(n64)
            if "cfv" in preds:
                preds["cfv"][i] = c_rule(n64, 64, hit, fa, ok)
            d64 = n64.max(0) < 64
            tal["dis64_valid"] += int((d64 & valid).sum())
            tal["dis64_all"] += int(d64.sum())
            nv64 = n64[:, valid]
            for c in range(C):
                lv[64][1][c] += np.bincount(nv64[c], minlength=65)
                lv[64][0][c] += np.bincount(nv64[c][gv == c], minlength=65)
    cms = {r: per_patch_cm(p, labels, C, ig) for r, p in preds.items()}
    ap = {}
    rare_m = np.zeros(C, bool)
    rare_m[M0_RARE7] = True
    for M in ((8,) if k0_only else (8, 64)):
        pos, cnt = lv[M]
        a = np.array([ap_levels(pos[c], cnt[c]) if c != ig and pos[c].sum() > 0 else np.nan for c in range(C)])
        other = [c for c in range(C) if c != ig and not rare_m[c] and not np.isnan(a[c])]
        ap[str(M)] = {"per_class": [None if np.isnan(x) else float(x) for x in a],
                      "rarest7_m0": float(np.nanmean(a[M0_RARE7])), "rest": float(np.nanmean(a[other]))}
    out = {"n": n, "sample_ids": sids, "cms": cms, "ap": ap,
           "disagreement": {"k8_nonvoid": tal["dis8_valid"] / tal["valid"], "k8_all": tal["dis8_all"] / tal["all"]},
           "written8_nonvoid": written8.tolist(), "truth_nonvoid": true_px.tolist()}
    if not k0_only:
        out["disagreement"].update({"full_nonvoid": tal["dis64_valid"] / tal["valid"],
                                    "full_all": tal["dis64_all"] / tal["all"]})
    return out


def miou_of(cm: np.ndarray) -> float:
    from step53_verdict import miou
    return float(miou(cm.sum(0), 19) * 100)


def summary(r: dict) -> dict:
    """The numbers of one model's reads: mIoU at each read, group IoU and written shares, AP, disagreement."""
    from step53_verdict import iou_per_class
    g = a2_groups()
    s = {"mIoU": {k: miou_of(v) for k, v in r["cms"].items()}, "ap": r["ap"], "disagreement": r["disagreement"]}
    s["groups_iou"] = {}
    s["groups_written"] = {}
    for k, v in r["cms"].items():
        pc = iou_per_class(v.sum(0), 19) * 100
        s["groups_iou"][k] = {gn: float(np.nanmean(pc[idx])) for gn, idx in g.items()}
        tot = v.sum((0, 1)).astype(float)
        tot[19] = 0
        s["groups_written"][k] = {gn: float(tot[idx].sum() / tot.sum()) for gn, idx in g.items()}
        s.setdefault("per_class_iou", {})[k] = [float(x) for x in pc]
    tt = next(iter(r["cms"].values())).sum((0, 2)).astype(float)
    tt[19] = 0
    s["groups_truth"] = {gn: float(tt[idx].sum() / tt.sum()) for gn, idx in g.items()}
    w = np.asarray(r["written8_nonvoid"], float)
    t = np.asarray(r["truth_nonvoid"], float)
    s["m0rare7_share_written8_nonvoid"] = float(w[M0_RARE7].sum() / w.sum())
    s["m0rare7_share_truth_nonvoid"] = float(t[M0_RARE7].sum() / t.sum())
    return s


# ============================================================================== the rule (pure)
def rule(pt: dict) -> dict:
    """pt[seed] = {'rl': {read: mIoU}, 'a': {...}, 'start': {...}} with the start's reads holding c8 and cfv.
    Returns the row and every condition's difference (plan §5, M3's implementation item 6)."""
    cond = {}
    for s, m in pt.items():
        rl, a, st = m["rl"], m["a"], m["start"]
        cond[s] = {"MA": {"fv_rl_minus_fv_start": (rl["fv"] - st["fv"], 1.0),
                          "fv_rl_minus_fv_a": (rl["fv"] - a["fv"], 0.5),
                          "fv_rl_minus_cfv_start": (rl["fv"] - st["cfv"], 0.5)},
                   "MB": {"k8_rl_minus_fv_start": (rl["k8"] - st["fv"], -0.5),
                          "k8_rl_minus_k8_a": (rl["k8"] - a["k8"], 0.5),
                          "k8_rl_minus_c8_start": (rl["k8"] - st["c8"], 0.5)},
                   "MC": {"k8_rl_minus_k8_start": (rl["k8"] - st["k8"], 2.0),
                          "k8_rl_minus_k8_a": (rl["k8"] - a["k8"], 0.5),
                          "k8_rl_minus_c8_start": (rl["k8"] - st["c8"], 0.5)}}
    holds = {row: all(all(d >= bar for d, bar in cond[s][row].values()) for s in cond) for row in ("MA", "MB", "MC")}
    holds_without_c = {row: all(all(d >= bar for name, (d, bar) in cond[s][row].items() if "_c" not in name.split("minus")[1])
                                for s in cond) for row in ("MA", "MB", "MC")}
    row = "M-A" if holds["MA"] else "M-B" if holds["MB"] else "M-C" if holds["MC"] else "M-D"
    note = None
    if row == "M-D":
        first = next((r for r in ("MA", "MB", "MC") if holds_without_c[r]), None)
        if first:
            note = (f"({first[0]}-{first[1]})'s conditions hold except the one against control C: the gain is one the "
                    "start's own decoding already gives")
    claim_read = {"M-A": "fv", "M-B": "k8", "M-C": "k8", "M-D": "k8"}[row]
    return {"row": row, "holds": holds, "holds_without_c": holds_without_c, "note": note, "claim_read": claim_read,
            "conditions": {s: {r: {k: {"diff": d, "bar": b, "ok": d >= b} for k, (d, b) in v.items()}
                               for r, v in c.items()} for s, c in cond.items()}}


# ============================================================================== GPU: generation and decode
def _setup(save: str, init_from: str, seg_root: Path, config: str):
    import rl_maps as RM
    a = SimpleNamespace(save=save, init_from=init_from, precision="fp32", config=config, seg_root=str(seg_root),
                        override=["seg.eval_split=val"])     # the RL overlay sets it null; s70j_b4375's own value
    env = RM._setup(a)
    torch = env["torch"]
    if env["device"] == "cuda":
        if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision() != "highest":
            raise SystemExit("fp32 with full fp32 matmuls is required (TF32 on)")
    return env


def _cache_check(env, ds, views):
    from eo.eval import seg as SEG
    torch = env["torch"]
    model, device = env["model"], env["device"]
    pr = [ds.prompt(int(v)) for v in views[:8]]
    ids = torch.stack([p[0] for p in pr]).to(device)
    pos = torch.stack([p[1] for p in pr]).to(device)
    slot = ds.lay.slot(ds.spec.arm)
    sp = ds.step_positions().to(device)
    cc = SEG.cache_check(model, ids, pos, slot, 6, autocast=None, step_positions=sp)
    cx = SEG.cache_check(model, ids, pos, slot, 6, autocast=None, cache_offset=1, step_positions=sp)
    if not (cc["within"] and cc["codes_in_slot"] and cx["max_abs_logit_diff"] > cc["tol"]):
        raise SystemExit(f"refused: the cache check fails or its control does not fire ({cc}, control {cx})")
    return {"cache_check": cc, "cache_check_control": cx}


def val_dataset(cfg, seg_root: Path):
    from eo.data import seg_dataset as SD
    spec = SD.spec_from_cfg(cfg, "eval")
    spec.root, spec.variant = Path(seg_root), "full"           # SegSpec is a plain class (eval_seg sets variant so)
    if (spec.task, spec.frames, spec.arm, spec.split) != ("pastis", "p7", "b4375_224", "val"):
        raise SystemExit(f"the eval spec is {spec}, not PASTIS-7's val on b4375_224")
    return SD.SegDataset(spec, max_length=None, seed=int(cfg.get("seed", 42)))


def decode_check(tok, codes_p: Path, maps_p: Path, n: int) -> dict:
    """M3-G7: A2's stored codes of the first n views decoded here against A2's stored class maps; control: the next
    sample's stored map."""
    from eo.rl import maps as MP
    codes = np.load(codes_p, mmap_mode="r")[:n]
    ref = np.load(maps_p, mmap_mode="r")[:n]
    eq = tot = eqx = 0
    for v in range(n):
        m = MP.decode(tok, np.asarray(codes[v]).astype(np.int64))
        r = np.asarray(ref[v])
        eq += int((m == r).sum())
        eqx += int((m == np.roll(r, -1, axis=0)).sum())
        tot += m.size
    res = {"n_views": n, "agree": eq / tot, "control_next_sample": eqx / tot}
    res["pass"] = res["agree"] >= 0.9999 and res["control_next_sample"] < 0.90
    return res


def cmd_gen(a) -> int:
    from eo.eval import seg as SEG
    from eo.rl import maps as MP
    out = Path(a.out)
    if (out / "record.json").exists():
        print(f"{out}: done already")
        return 0
    t_all = time.time()
    env = _setup(a.save, a.init_from, Path(a.seg_root), a.config)
    torch = env["torch"]
    if a.expect_sha256 and env["save_sha256"] != a.expect_sha256:
        raise SystemExit(f"{a.save}: weights {env['save_sha256']} != {a.expect_sha256}")
    if a.expect_gpu and a.expect_gpu not in env["dev_name"]:
        raise SystemExit(f"expected {a.expect_gpu}, CUDA returned {env['dev_name']}")
    ds = val_dataset(env["cfg"], Path(a.seg_root))
    tv = ds.views
    views = tv.view.values
    if len(views) != N_VIEWS or not (tv.k.values.reshape(-1, 8) == np.arange(8)).all():
        raise SystemExit(f"{len(views)} val views, or not patch-major k = 0..7")
    if a.k0_only:
        views = views[tv.k.values == 0]
    if a.limit:
        views = views[: a.limit]
    tok = MP.load_tokenizer(MP.ARM, env["device"], root=a.tokenizer_root)
    rec = {"what": "Paper C flagship 2, M3's val generation (eo/scripts/rl_m3.py gen; docs/plans/paper_c_rl.md §5, "
                   "M3's implementation)", "save": str(a.save), "save_weights_sha256": env["save_sha256"],
           "init_from": str(a.init_from), "config": a.config, "overrides": env["overrides"], "seg_root": str(a.seg_root),
           "split": "val", "variant": "full", "k": K, "temperature": a.temperature, "seed": a.seed, "batch": a.batch,
           "precision": "fp32", "matmul_precision": torch.get_float32_matmul_precision(),
           "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32), "device": env["dev_name"],
           "k0_only": bool(a.k0_only), "limit": a.limit, "n_views": int(len(views)), "tokenizer": tok.frozen}
    if a.check_codes:
        t0 = time.time()
        rec["g7_decode_check"] = decode_check(tok, Path(a.check_codes), Path(a.check_maps), a.check_n)
        rec["g7_decode_check"]["seconds"] = time.time() - t0
        print("M3-G7", json.dumps(rec["g7_decode_check"]), flush=True)
        if not rec["g7_decode_check"]["pass"]:
            write_json(out / "g7_failed.json", rec)
            raise SystemExit("M3-G7 fails: not generating")
    rec.update(_cache_check(env, ds, views))
    if env["device"] == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    res = SEG.generate_views(env["model"], ds, np.asarray(views, np.int64), "full", K, False, a.temperature, a.seed,
                             a.batch, env["device"], autocast=None, log_every=1)
    rec["generation_seconds"] = time.time() - t0
    rec["peak_memory_gib"] = (torch.cuda.max_memory_allocated() / 2 ** 30) if env["device"] == "cuda" else None
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "codes.npy", res["codes"])
    np.save(out / "slot_mass.npy", res["slot_mass"])
    t0 = time.time()
    cm = np.lib.format.open_memmap(out / "classmaps.npy", mode="w+", dtype=np.uint8, shape=(len(views), K, 128, 128))
    for v in range(len(views)):
        cm[v] = MP.decode(tok, res["codes"][v].astype(np.int64))
    cm.flush()
    del cm
    rec["decode_seconds"] = time.time() - t0
    sel = tv.set_index("view").loc[views]
    write_json(out / "views.json", {"view": [int(x) for x in views], "sample_id": [str(x) for x in sel.sample_id],
                                    "k": [int(x) for x in sel.k]})
    rec.update({"slot_mass_mean": float(res["slot_mass"].mean()), "codes_sha256": sha256_file(out / "codes.npy"),
                "classmaps_sha256": sha256_file(out / "classmaps.npy"), "seconds_total": time.time() - t_all,
                "host": socket.gethostname(), "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    write_json(out / "record.json", rec)
    print(f"wrote {out}: {len(views)} views x K {K}, generation {rec['generation_seconds']:.0f} s, decode "
          f"{rec['decode_seconds']:.0f} s, peak {rec['peak_memory_gib']} GiB", flush=True)
    return 0


def t_star(grid: dict, target: float) -> dict:
    """Item 10's rule: T* by linear interpolation between the two adjacent grid points that bracket the target,
    rounded to 0.01; above T = 1.00's point -> 1.00; never reached down to the floor -> the floor, not matched."""
    ts = sorted(grid, reverse=True)
    d = [grid[t] for t in ts]
    if target >= d[0]:
        return {"T": 1.00, "matched": False, "why": "the target lies at or above T = 1.00's disagreement"}
    for (t1, d1), (t2, d2) in zip(zip(ts, d), zip(ts[1:], d[1:])):
        if d1 > target >= d2:
            t = t2 + (target - d2) * (t1 - t2) / (d1 - d2)
            return {"T": round(t + 1e-12, 2), "matched": True, "bracket": [t2, t1], "exact": t}
    return {"T": ts[-1], "matched": False, "why": f"no grid point down to {ts[-1]} reaches the target"}


def drawn(seg_root: Path, n: int):
    """rl_m2_beside.drawn, copied (code_rl3 on lts4 has no rl_m2_beside.py): the first n patches of M0's draw,
    default_rng(20261209).permutation(1200)[:n] over the pinned training patches in the views table's order, at k = 0."""
    import rl_maps as RM
    t, order = RM.pinned(seg_root)
    pos = np.random.default_rng(20261209).permutation(1200)[:n]
    sidx = order[pos]
    k0 = t[t.k == 0].set_index("sample_idx")
    return sidx, k0.loc[sidx, "view"].to_numpy(np.int64), k0.loc[sidx, "sample_id"].to_numpy(np.int64), order


def cmd_tgrid(a) -> int:
    import rl_maps as RM
    from eo.eval import seg as SEG
    from eo.rl import maps as MP
    out = Path(a.out)
    if out.exists():
        print(f"{out}: done already")
        return 0
    env = _setup(a.save, a.init_from, Path(a.seg_root), a.config)
    if a.expect_sha256 and env["save_sha256"] != a.expect_sha256:
        raise SystemExit(f"{a.save}: weights {env['save_sha256']} != {a.expect_sha256}")
    ds = RM._dataset(env["cfg"])
    sidx, views, sids, _ = drawn(Path(a.seg_root), a.n)
    tv = ds.views.set_index("view")
    if (tv.loc[views, "k"].values != 0).any() or not np.array_equal(tv.loc[views, "sample_idx"].values, sidx):
        raise SystemExit("the drawn views are not the patches' k = 0 views")
    tok = MP.load_tokenizer(MP.ARM, env["device"], root=a.tokenizer_root)
    truth = MP.Truth()
    labels = np.stack([truth.served(int(s), 0) for s in sids])
    nv = labels != 19
    chk = _cache_check(env, ds, views)
    target = T_TARGET[a.seed_of]
    grid, secs = {}, {}

    def measure(T):
        t0 = time.time()
        res = SEG.generate_views(env["model"], ds, np.asarray(views, np.int64), "full", K, False, T, 0, a.batch,
                                 env["device"], autocast=None)
        maps = np.stack([MP.decode(tok, res["codes"][i].astype(np.int64)) for i in range(len(views))])
        agree = (maps == maps[:, :1]).all(1)
        secs[T] = time.time() - t0
        return float(1 - agree[nv].mean())

    for T in T_GRID:
        grid[T] = measure(T)
        print(f"T {T:.2f}: disagreement {grid[T]:.4f} ({secs[T]:.0f} s)", flush=True)
    T = T_GRID[-1]
    while grid[T] > target and T - 0.05 >= T_FLOOR - 1e-9:
        T = round(T - 0.05, 2)
        grid[T] = measure(T)
        print(f"T {T:.2f}: disagreement {grid[T]:.4f} ({secs[T]:.0f} s)", flush=True)
    ts = t_star(grid, target)
    write_json(out, {"what": "Paper C flagship 2, M3's temperature grid (plan §5, M3's implementation item 10)",
                     "save": str(a.save), "save_weights_sha256": env["save_sha256"], "seed": a.seed_of,
                     "target_rl_disagreement_nonvoid": target, "n": int(len(views)), "batch": a.batch,
                     "grid_disagreement_nonvoid": {f"{t:.2f}": v for t, v in grid.items()},
                     "seconds": {f"{t:.2f}": v for t, v in secs.items()}, "t_star": ts, **chk,
                     "device": env["dev_name"], "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    print(json.dumps(ts))
    return 0


# ============================================================================== CPU: reads
def load_gen(d: Path):
    maps = np.load(d / "classmaps.npy", mmap_mode="r")
    vj = json.loads((d / "views.json").read_text())
    return maps, vj


def labels_for(sids):
    import step70e_read as RD
    return RD.labels_for(sids)


def counts_entries(path: str, want_sha256: str) -> np.ndarray:
    """A seed's M2 counts file (the start's training counts), refused unless it hashes to M2's record of that seed."""
    if not want_sha256 or sha256_file(path) != want_sha256:
        raise SystemExit(f"{path} does not hash to {want_sha256}")
    return np.load(path)["entries"]


def cmd_read(a) -> int:
    d = Path(a.gen)
    maps, vj = load_gen(d)
    rec = json.loads((d / "record.json").read_text()) if (d / "record.json").exists() else {}
    k0 = bool(rec.get("k0_only")) or a.k0_only
    step = 1 if k0 else 8
    n = len(vj["k"]) // step
    sids = [vj["sample_id"][step * i] for i in range(n)]
    labels = labels_for(sids)
    entries = counts_entries(a.counts, a.counts_sha256) if a.counts else None
    t0 = time.time()
    r = read_maps(maps, vj, labels, entries, k0_only=k0)
    s = summary(r)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), **{f"cm_{k}": v for k, v in r["cms"].items()})
    doc = {"gen": str(d), "record": rec, "counts": a.counts, "counts_sha256": sha256_file(a.counts) if a.counts else None,
           "k0_only": k0, "n": r["n"], "sample_ids": r["sample_ids"], **s, "seconds": time.time() - t0,
           "npz_sha256": sha256_file(out.with_suffix(".npz"))}
    write_json(out.with_suffix(".json"), doc)
    print(json.dumps({"mIoU": s["mIoU"], "disagreement": s["disagreement"]}, default=float))
    return 0


def cmd_rule(a) -> int:
    import step70_read as S70
    R = Path(a.reads)

    def load(name):
        j = json.loads((R / f"{name}.json").read_text())
        z = np.load(R / f"{name}.npz")
        return j, {k[3:]: z[k] for k in z.files}

    pt, cms = {}, {}
    for s in (42, 43):
        pt[s] = {}
        for m in ("rl", "a", "start"):
            j, c = load(f"{m}_s{s}")
            pt[s][m] = j["mIoU"]
            cms[(m, s)] = c
    res = rule(pt)
    # bootstrap intervals beside each condition (A2's paired bootstrap)
    src = {"fv_rl_minus_fv_start": (("rl", "fv"), ("start", "fv")), "fv_rl_minus_fv_a": (("rl", "fv"), ("a", "fv")),
           "fv_rl_minus_cfv_start": (("rl", "fv"), ("start", "cfv")),
           "k8_rl_minus_fv_start": (("rl", "k8"), ("start", "fv")), "k8_rl_minus_k8_a": (("rl", "k8"), ("a", "k8")),
           "k8_rl_minus_c8_start": (("rl", "k8"), ("start", "c8")),
           "k8_rl_minus_k8_start": (("rl", "k8"), ("start", "k8"))}
    boot = {}
    for s in (42, 43):
        boot[s] = {}
        for k, ((m1, r1), (m2, r2)) in src.items():
            boot[s][k] = S70.pair(cms[(m1, s)][r1], cms[(m2, s)][r2])
    res["bootstrap"] = boot
    # beside: control B (seed 42) and the temperature-matched starts
    cr = res["claim_read"]
    bes = {}
    if (R / "b_s42.json").exists():
        jb, cb = load("b_s42")
        bes["B_s42"] = {"read": cr, "rl_minus_b": pt[42]["rl"][cr] - jb["mIoU"][cr],
                        "sharpening": pt[42]["rl"][cr] - jb["mIoU"][cr] < 0.5,
                        "bootstrap": S70.pair(cms[("rl", 42)][cr], cb[cr]), "b": jb["mIoU"]}
    for s in (42, 43):
        nm = f"startT_s{s}"
        if (R / f"{nm}.json").exists():
            jt, ct = load(nm)
            rd = cr if cr in ("k1", "k8") else "k8"
            bes[nm] = {"read": rd, "rl_minus_startT": pt[s]["rl"][rd] - jt["mIoU"][rd],
                       "sharpening_alone": pt[s]["rl"][rd] - jt["mIoU"][rd] < 0.5,
                       "both_reads": {r: pt[s]["rl"][r] - jt["mIoU"][r] for r in ("k1", "k8")},
                       "t": jt.get("record", {}).get("temperature"), "startT": jt["mIoU"]}
    res["beside"] = bes
    res["points"] = pt
    write_json(Path(a.out), res)
    print(json.dumps({"row": res["row"], "note": res["note"], "holds": res["holds"]}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("gen")
    x.add_argument("--save", required=True)
    x.add_argument("--init-from", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--config", default=CONFIG)
    x.add_argument("--seg-root", default=str(TTA_ROOT))
    x.add_argument("--tokenizer-root", default=None)
    x.add_argument("--expect-sha256", default=None)
    x.add_argument("--expect-gpu", default=None)
    x.add_argument("--temperature", type=float, default=1.0)
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--batch", type=int, default=256)
    x.add_argument("--k0-only", action="store_true")
    x.add_argument("--limit", type=int, default=None)
    x.add_argument("--check-codes", default=None)
    x.add_argument("--check-maps", default=None)
    x.add_argument("--check-n", type=int, default=256)
    x = sub.add_parser("tgrid")
    x.add_argument("--save", required=True)
    x.add_argument("--init-from", required=True)
    x.add_argument("--out", required=True, help="a json file")
    x.add_argument("--seed-of", type=int, required=True, choices=(42, 43))
    x.add_argument("--config", default=CONFIG)
    x.add_argument("--seg-root", default=str(SEG_ROOT))
    x.add_argument("--tokenizer-root", default=None)
    x.add_argument("--expect-sha256", default=None)
    x.add_argument("--n", type=int, default=128)
    x.add_argument("--batch", type=int, default=128)
    x = sub.add_parser("read")
    x.add_argument("--gen", required=True)
    x.add_argument("--out", required=True, help="a path prefix: <out>.json and <out>.npz")
    x.add_argument("--counts", default=None)
    x.add_argument("--counts-sha256", default=None)
    x.add_argument("--k0-only", action="store_true")
    x = sub.add_parser("rule")
    x.add_argument("--reads", required=True)
    x.add_argument("--out", required=True)
    a = ap.parse_args()
    return {"gen": cmd_gen, "tgrid": cmd_tgrid, "read": cmd_read, "rule": cmd_rule}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
