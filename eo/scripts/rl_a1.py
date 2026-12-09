#!/usr/bin/env python
"""Paper C flagship 2, A1: the reads of Route C on PASTIS-7, with and without the Lovász-softmax loss
(docs/plans/paper_c_rl.md §5, "A1" and "A1's implementation"). `.venv`.

    predict (one GPU)  a Route C save's maps on the TTA root's 3,856 val views (fold 4's 482 patches x the 8 dihedral
                       variants, patch-major), at fp32 with full fp32 matmuls (TF32 off), the model built as training built
                       it (seg_head.build_head_model: compose, LoRA, the head, the save's whole state strict-loaded). Per
                       patch: each view's pooled native logits, their softmax brought back to k = 0 (to_k0, checked on the
                       labels: every view's label brought back equals view 0's), then
                         plain   view k = 0's argmax, void masked (Route C's own read);
                         v8a<α>  the mean of the 8 views' probabilities times w_c = f_c^-α (7.0e's class prior), argmax with
                                 void masked, at α = 0 (D12 pair (i)), 0.25 (D12 pair (ii): RL's K8c α, rl_m3.ALPHA_K8)
                                 and 0.5 (C2.0's read at p7j196's full-vote power, beside).
                       The cost: the forward seconds of all 3,856 views (synchronised), and the FLOPs of one view's forward
                       (torch's FlopCounterMode on one batch, divided by its views). Writes <out>/{preds.npz, record.json}.
    read    (CPU)      one run's per-patch confusion matrices and mIoU at each read, against the labels M3 scored
                       (rl_m3.labels_for), with the per-class IoU -> <out>.json and <out>.npz.
    rule    (CPU)      the rule (plan §A1, D12) on both seeds' reads of both arms, against M3's gains (its reads/*.json):
                       pair (i) RL's K8 gain against Lovász's v8a0 gain, pair (ii) RL's K8c gain against Lovász's v8a0.25
                       gain; RL specific iff it leads by > 1.0 in both; Lovász buys on (ii). A2's paired bootstrap beside
                       every Lovász gain -> rule.json.
Never reads a test split (SegSpec refuses one).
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

import numpy as np

REPO = Path(os.environ.get("MOR_EO_CODE") or Path(__file__).resolve().parents[2])
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo" / "scripts"))
sys.path.insert(0, str(REPO / "eo" / "experiments" / "segmentation"))

CONFIGS = {"ce": "eo_seg/s70j_c_p7", "ce_lovasz": "eo_seg/s70j_c_p7_lovasz"}
N_VIEWS, N_PATCH, C, IG = 3856, 482, 20, 19
ALPHAS = (0.0, 0.25, 0.5)
#: D12 (plan §A1): (RL's read in M3, Route C's read here); both pairs decide. RL's K8c is M3's K8 vote corrected at
#: rl_m3.ALPHA_K8 = 0.25, so pair (ii) reads the 8 views at the same 0.25.
PAIRS = {"i": ("k8", "v8a0"), "ii": ("k8c", "v8a0.25")}
BUYS_PAIR = "ii"
PRIOR = Path("/data/enric/reports/a2_seg/step70e/class_prior.json")
M3_READS = Path("/data/enric/reports/paper_c/rl/m3/20261208_0116/reads")


def read_names():
    return ["plain"] + [f"v8a{a:g}" for a in ALPHAS]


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


def class_weights(alpha: float, prior: Path = PRIOR) -> np.ndarray:
    import step70e_votes as VT
    return VT.class_weights(json.loads(prior.read_text()), alpha, C, IG)


def to_k0_t(x, k: int):
    """step70e_votes.to_k0 on a torch tensor's last two axes (the inverse of the dihedral variant k)."""
    import torch
    z = torch.flip(x, dims=(-1,)) if k >= 4 else x
    return torch.rot90(z, -(k % 4), dims=(-2, -1))


# ============================================================================== predict (GPU)
def cmd_predict(a) -> int:
    import torch
    out = Path(a.out)
    if (out / "record.json").exists():
        print(f"{out}: done already")
        return 0
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.expect_gpu and (dev != "cuda" or a.expect_gpu not in torch.cuda.get_device_name(0)):
        raise SystemExit(f"expected a {a.expect_gpu}, got {torch.cuda.get_device_name(0) if dev == 'cuda' else 'no GPU'}")
    import step70e_votes as VT
    from eo.data import seg_dataset as SD
    from eo.finetune.seg_head import build_head_model
    ck = Path(a.checkpoint)
    wfile = next((ck / f for f in ("model.safetensors", "pytorch_model.bin") if (ck / f).exists()), None)
    if wfile is None:
        raise SystemExit(f"no weights in {ck}")
    wsha = sha256_file(wfile)
    if a.expect_sha256 and wsha != a.expect_sha256:
        raise SystemExit(f"{wfile}: {wsha} != {a.expect_sha256}")
    ov = [f"finetune.init_from={a.init_from}", f"seg.root={a.seg_root}", f"seed={a.seed}"]
    model, cfg = build_head_model(a.config, str(ck), device=dev, overrides=ov)
    model.float().eval()
    if model.loss_kind != a.loss:
        raise SystemExit(f"{a.config} builds loss {model.loss_kind}, not {a.loss}")
    ds = SD.build(cfg, "eval")
    v = ds.views
    v = v.sort_values(["sample_idx", "k"]) if "sample_idx" in v.columns else v
    views = v.view.to_numpy()
    ks = v.k.to_numpy()
    n = len(views) // 8 if a.limit is None else int(a.limit)
    if a.limit is None and len(views) != N_VIEWS:
        raise SystemExit(f"{len(views)} val views on {a.seg_root}, not the TTA root's {N_VIEWS}")
    if not (ks[: 8 * n].reshape(n, 8) == np.arange(8)).all():
        raise SystemExit("the views are not patch-major k = 0..7")
    sids = [str(x) for x in v.sample_id.to_numpy()[: 8 * n: 8]]
    prior = Path(a.prior)
    if a.prior_sha256 and sha256_file(prior) != a.prior_sha256:
        raise SystemExit(f"{prior} does not hash to {a.prior_sha256}")
    ws = {al: torch.tensor(class_weights(al, prior), dtype=torch.float32, device=dev) for al in ALPHAS}
    preds = {r: np.empty((n, 128, 128), np.uint8) for r in read_names()}
    labels = np.empty((n, 128, 128), np.uint8)
    t0 = time.time()
    per = max(1, int(a.batch) // 8)
    fwd_s, flops_per_view = 0.0, None
    with torch.no_grad():
        for p0 in range(0, n, per):
            pts = list(range(p0, min(n, p0 + per)))
            vs = [int(views[8 * i + k]) for i in pts for k in range(8)]
            items = [ds.head_item(x, "full") for x in vs]
            x = {key: torch.stack([it[key] for it in items]).to(dev) for key in ("input_ids", "attention_mask",
                                                                                   "position_ids")}
            if flops_per_view is None:               # the FLOPs of one forward, counted once on the first batch
                try:
                    from torch.utils.flop_counter import FlopCounterMode
                    fc = FlopCounterMode(display=False)
                    with fc:
                        model.pooled_logits(x["input_ids"], x["attention_mask"], x["position_ids"])
                    flops_per_view = fc.get_total_flops() / len(vs)
                except Exception as e:                # pragma: no cover
                    flops_per_view = f"not counted: {type(e).__name__}: {e}"
            if dev == "cuda":
                torch.cuda.synchronize()
            tf = time.time()
            nat = model.pooled_logits(x["input_ids"], x["attention_mask"], x["position_ids"]).float()   # (8P, C, 128, 128)
            if dev == "cuda":
                torch.cuda.synchronize()
            fwd_s += time.time() - tf
            prob = torch.softmax(nat, dim=1)
            for j, i in enumerate(pts):
                lab = [items[8 * j + k]["seg_labels"].numpy() for k in range(8)]
                for k in range(8):                          # the frame check: each view's label brought back = view 0's
                    if not np.array_equal(VT.to_k0(lab[k], k), lab[0]):
                        raise SystemExit(f"patch {sids[i]}: view k={k}'s label brought back differs from k=0's")
                labels[i] = lab[0]
                s0 = nat[8 * j].clone()
                s0[IG] = -float("inf")
                preds["plain"][i] = s0.argmax(0).to(torch.uint8).cpu().numpy()
                pk0 = torch.stack([to_k0_t(prob[8 * j + k], k) for k in range(8)]).mean(0)          # (C, 128, 128)
                for al in ALPHAS:
                    sc = pk0 * ws[al][:, None, None]
                    sc[IG] = -float("inf")
                    preds[f"v8a{al:g}"][i] = sc.argmax(0).to(torch.uint8).cpu().numpy()
            if (p0 // per) % 10 == 0:
                print(f"  {pts[-1] + 1}/{n} patches ({time.time() - t0:.0f} s)", flush=True)
    secs = time.time() - t0
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "preds.npz", labels=labels, **preds)
    rec = {"config": a.config, "loss": model.loss_kind, "checkpoint": str(ck), "weights_sha256": wsha,
           "init_from": a.init_from, "seg_root": a.seg_root, "seed": a.seed, "n_patches": n, "sample_ids": sids,
           "reads": read_names(), "alphas": list(ALPHAS), "prior": str(prior), "prior_sha256": sha256_file(prior),
           "precision": "fp32 (highest matmul, TF32 off)", "batch_views": 8 * per, "seconds": secs,
           "cost": {"forward_seconds_all_views": fwd_s, "views": 8 * n, "forward_seconds_per_view": fwd_s / (8 * n),
                    "flops_per_view_forward": flops_per_view,
                    "per_read_per_patch": {"plain": "1 view's forward", "v8a*": "8 views' forwards (the same 8 for "
                                           "every alpha)"}},
           "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "host": socket.gethostname(),
           "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None,
           "preds_sha256": sha256_file(out / "preds.npz"), "written": time.strftime("%F %T")}
    write_json(out / "record.json", rec)
    print(f"predicted {n} patches in {secs:.0f} s -> {out}")
    return 0


# ============================================================================== read (CPU)
def score(preds: dict, labels: np.ndarray) -> dict:
    from step4_score import miou, per_patch_cm
    from step53_verdict import iou_per_class
    cms = {r: per_patch_cm(p, labels, C, IG) for r, p in preds.items()}
    return {"cms": cms, "mIoU": {r: float(miou(c.sum(0), IG) * 100) for r, c in cms.items()},
            "per_class_iou": {r: [float(x) for x in iou_per_class(c.sum(0), IG) * 100] for r, c in cms.items()}}


def cmd_read(a) -> int:
    import rl_m3 as M3
    d = Path(a.pred)
    rec = json.loads((d / "record.json").read_text())
    if sha256_file(d / "preds.npz") != rec["preds_sha256"]:
        raise SystemExit(f"{d}/preds.npz differs from its record")
    z = np.load(d / "preds.npz")
    sids = rec["sample_ids"]
    labels = M3.labels_for(sids)                            # the labels M3 scored (the served k = 0 maps)
    agree = float((labels == z["labels"]).mean())
    if agree != 1.0:
        raise SystemExit(f"the job's labels equal M3's on {agree:.6f} of pixels, not all")
    s = score({r: z[r] for r in rec["reads"]}, labels)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), **{f"cm_{k}": v for k, v in s["cms"].items()})
    doc = {"pred": str(d), "record": {k: v for k, v in rec.items() if k != "sample_ids"}, "n": len(sids),
           "labels_equal_m3": agree, "mIoU": s["mIoU"], "per_class_iou": s["per_class_iou"],
           "npz_sha256": sha256_file(out.with_suffix(".npz"))}
    write_json(out.with_suffix(".json"), doc)
    print(json.dumps(doc["mIoU"]))
    return 0


# ============================================================================== rule (CPU)
def rule(pt: dict, m3: dict) -> dict:
    """The plan's A1 rule with D12's pairs. pt[seed]["ce" | "ce_lovasz"][read] and m3[seed]["rl" | "start"][read], mIoU
    points. Per pair: RL's gain (its read, RL - start) and Lovász's gain (Route C's read, CE + L - CE), each the mean of
    the seeds. RL is specific to the decoder iff RL's gain - Lovász's gain > 1.0 in BOTH pairs. Lovász buys iff its
    mean gain on pair (ii) >= 1.0, with both seeds above (read here as: each seed's gain > 0)."""
    seeds = sorted(pt)
    out = {"pairs": {}}
    for name, (rr, cr) in PAIRS.items():
        rg = {s: m3[s]["rl"][rr] - m3[s]["start"][rr] for s in seeds}
        lg = {s: pt[s]["ce_lovasz"][cr] - pt[s]["ce"][cr] for s in seeds}
        rm, lm = float(np.mean(list(rg.values()))), float(np.mean(list(lg.values())))
        out["pairs"][name] = {"rl_read": rr, "route_c_read": cr, "rl_gain": rg, "rl_gain_mean": rm, "lovasz_gain": lg,
                              "lovasz_gain_mean": lm, "rl_minus_lovasz": rm - lm, "rl_leads_by_more_than_1": rm - lm > 1.0,
                              # D15, beside the decision: the stricter per-seed reading
                              "per_seed_rl_minus_lovasz": {s: rg[s] - lg[s] for s in seeds},
                              "each_seed_rl_leads_by_more_than_1": bool(all(rg[s] - lg[s] > 1.0 for s in seeds))}
    b = out["pairs"][BUYS_PAIR]
    out["lovasz_buys"] = bool(b["lovasz_gain_mean"] >= 1.0 and all(g > 0 for g in b["lovasz_gain"].values()))
    out["d15_beside"] = {"lovasz_each_seed_ge_1": bool(all(g >= 1.0 for g in b["lovasz_gain"].values())),
                         "rl_specific_each_seed_in_both_pairs": bool(all(p["each_seed_rl_leads_by_more_than_1"]
                                                                         for p in out["pairs"].values()))}
    out["rl_specific_to_decoder"] = bool(all(p["rl_leads_by_more_than_1"] for p in out["pairs"].values()))
    return out


def cmd_rule(a) -> int:
    import step70_read as S70
    R = Path(a.reads)

    def load(p: Path):
        j = json.loads(p.with_suffix(".json").read_text())
        zz = np.load(p.with_suffix(".npz"))
        return j, {k[3:]: zz[k] for k in zz.files}
    pt, cms, m3 = {}, {}, {}
    for s in (42, 43):
        pt[s] = {}
        for arm in ("ce", "ce_lovasz"):
            j, c = load(R / f"{arm}_s{s}")
            pt[s][arm], cms[(arm, s)] = j["mIoU"], c
        m3[s] = {m: json.loads((Path(a.m3_reads) / f"{m}_s{s}.json").read_text())["mIoU"] for m in ("rl", "start")}
    res = rule(pt, m3)
    res["points"] = pt
    res["m3"] = {s: {m: {r: m3[s][m][r] for r in ("k1", "k8", "k8c", "fv")} for m in m3[s]} for s in m3}
    # beside, deciding nothing: every read's Lovász gain with A2's paired bootstrap, and the other pairs
    boot = {s: {r: S70.pair(cms[("ce_lovasz", s)][r], cms[("ce", s)][r]) for r in read_names()} for s in (42, 43)}
    res["bootstrap_lovasz_gain"] = boot
    pairs = {"K1 vs plain view 0 (one pass each)": ("k1", "plain"),
             "full vote (0.5) vs 8 views at 0.5 (C2.0's read)": ("fv", "v8a0.5")}
    res["beside_pairs"] = {}
    for name, (rr, cr) in pairs.items():
        rgain = float(np.mean([m3[s]["rl"][rr] - m3[s]["start"][rr] for s in (42, 43)]))
        lgain = float(np.mean([pt[s]["ce_lovasz"][cr] - pt[s]["ce"][cr] for s in (42, 43)]))
        res["beside_pairs"][name] = {"rl_gain": rgain, "lovasz_gain": lgain, "rl_minus_lovasz": rgain - lgain}
    res["written"] = time.strftime("%F %T")
    write_json(R / "rule.json", res)
    res["cost"] = {}
    for s in (42, 43):
        for arm in ("ce", "ce_lovasz"):
            j = json.loads((R / f"{arm}_s{s}.json").read_text())
            res["cost"][f"{arm}_s{s}"] = j["record"].get("cost")
    print(json.dumps({k: res[k] for k in ("pairs", "lovasz_buys", "rl_specific_to_decoder", "d15_beside")}, default=float))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--config", required=True, choices=sorted(CONFIGS.values()))
    p.add_argument("--loss", required=True, choices=sorted(CONFIGS))
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--init-from", required=True)
    p.add_argument("--seg-root", required=True, help="the TTA root (fold 4 x 8 dihedral variants)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--batch", type=int, default=32, help="views a forward (a multiple of 8)")
    p.add_argument("--limit", type=int, default=None, help="the first N patches only (the smoke)")
    p.add_argument("--expect-sha256", default=None)
    p.add_argument("--expect-gpu", default=None)
    p.add_argument("--prior", default=str(PRIOR), help="7.0e's class_prior.json (on lts4: its pushed copy)")
    p.add_argument("--prior-sha256", default=None)
    p.add_argument("--out", required=True)
    r = sub.add_parser("read")
    r.add_argument("--pred", required=True)
    r.add_argument("--out", required=True, help="<dir>/<arm>_s<seed> (writes .json and .npz)")
    u = sub.add_parser("rule")
    u.add_argument("--reads", required=True)
    u.add_argument("--m3-reads", default=str(M3_READS))
    a = ap.parse_args()
    return {"predict": cmd_predict, "read": cmd_read, "rule": cmd_rule}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
