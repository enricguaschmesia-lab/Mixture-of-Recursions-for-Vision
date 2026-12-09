#!/usr/bin/env python
"""Paper C flagship 2, M2's beside decodes on training patches (docs/plans/paper_c_rl.md §5, "M2's implementation" item
7, 2026-12-06). `.venv`; run from M2's local twin of code_rl3 (so that the shared map files are a60e1b7's). Decides
nothing: M2 reads nothing on val, and M3's reads are the rule.

    python eo/scripts/rl_m2_beside.py decode --save <checkpoint> --start <the seed's p7j196 save> \
        --init-from <base> --counts <the seed's M2 counts npz> --out <prefix> [--n 128] [--seed 0] [--batch 16]
    python eo/scripts/rl_m2_beside.py table --dir /data/enric/reports/paper_c/rl/m2/beside   # every decode, side by side
    python eo/scripts/rl_m2_beside.py logs --dir /data/enric/reports/paper_c/rl/m2/<stamp> [--out <json>]   # from the logs

A save decodes the first N patches of M0's draw (numpy default_rng(20261209).permutation(1200)[:N] over the pinned
training patches in the views table's order) at view 0, K = 8, T = 1.0, seed 0, with the reads' generator (rl_maps.py's
_generate: eo.eval.seg.generate_views after the KV-cache check and its control), at fp32 with full fp32 matmuls, and the
frozen tokenizer at fp32. On those maps:
  - the 7 rarest classes' share of written pixels (the trainer's 7: rarest by true pixels over the 1,200 training
    patches, eo/rl/maps.rare_classes), over all pixels and over non-void pixels, beside the truth's share of the same
    classes over the same patches' non-void pixels; M0's val-based 7 beside;
  - the share of non-void pixels the 8 samples do not all agree on (all pixels beside), as M0 and RL18 read it;
  - the exact KL a map against the start: on the model's own 8 maps, at each of the 196 steps over the slot's 4,375 codes
    (eo/rl/rloo.map_logprobs, sequence_kl: training's measure), summed over the steps, the mean over maps. For the start
    itself it must read 0 (checked: <= 1e-4 nats a map, or the decode is refused);
  - the K = 8 vote's mIoU and the mean per-sample reward at the counts file's weights (rl_maps.py decode's measures).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import rl_maps as RM                                                       # noqa: E402

M0_SEED, N_PINNED = 20261209, 1200
M0_RARE7 = [6, 10, 12, 13, 15, 17, 18]          # M0's 7 rarest by val pixel share (13, 18, 17, 6, 10, 12, 15)
START_SELF_KL = 1e-4


def drawn(seg_root: Path, n: int):
    t, order = RM.pinned(seg_root)
    pos = np.random.default_rng(M0_SEED).permutation(N_PINNED)[:n]
    sidx = order[pos]
    k0 = t[t.k == 0].set_index("sample_idx")
    return sidx, k0.loc[sidx, "view"].to_numpy(np.int64), k0.loc[sidx, "sample_id"].to_numpy(np.int64), order


def cmd_decode(a) -> int:
    from eo.rl import maps as MP
    from eo.rl import reward as RW
    from eo.rl import rloo as RO
    env = RM._setup(SimpleNamespace(**{**vars(a), "save": a.save}))
    torch = env["torch"]
    ref_env = RM._setup(SimpleNamespace(**{**vars(a), "save": a.start}))
    ref = ref_env["model"].eval()
    ds = RM._dataset(env["cfg"])
    sidx, views, sids, order = drawn(Path(a.seg_root), a.n)
    tv = ds.views.set_index("view")
    if (tv.loc[views, "k"].values != 0).any() or not np.array_equal(tv.loc[views, "sample_idx"].values, sidx):
        raise SystemExit("the drawn views are not the patches' k = 0 views")
    res, chk = RM._generate(env, ds, views, a.k, a.seed, a.batch)
    codes = res["codes"].astype(np.int64)                                   # (n, K, G), raster order
    # the exact KL a map against the start, on the model's own maps (training's measure)
    dev, ac = env["device"], env["ac"]
    slot = tuple(int(x) for x in ds.lay.slot(ds.spec.arm))
    sp = ds.step_positions().to(dev)
    seq = codes[..., ds.seq_order]                                          # raster -> sequence order
    if not np.array_equal(ds.to_raster(seq), codes):
        raise SystemExit("sequence order does not invert to_raster")
    kl = np.zeros(codes.shape[:2], np.float64)
    logp = np.zeros(codes.shape[:2], np.float64)
    t0 = time.time()
    model = env["model"].eval()
    with torch.no_grad():
        for s in range(0, len(views), a.kl_batch):
            vs = views[s:s + a.kl_batch]
            pr = [ds.prompt(int(v)) for v in vs]
            ids = torch.stack([p[0] for p in pr]).to(dev)
            pos = torch.stack([p[1] for p in pr]).to(dev)
            c = torch.as_tensor(seq[s:s + len(vs)], device=dev)
            lp = RO.map_logprobs(model, ids, pos, c, slot, sp, autocast=ac)
            lr = RO.map_logprobs(ref, ids, pos, c, slot, sp, autocast=ac)
            live = torch.ones(lp.shape[:2], dtype=torch.bool, device=dev)
            em = c.reshape(-1, c.shape[-1])
            kl[s:s + len(vs)] = RO.sequence_kl(lp, lr, live).reshape(len(vs), -1).double().cpu().numpy()
            logp[s:s + len(vs)] = RO.sequence_logp(lp, em, live).reshape(len(vs), -1).double().cpu().numpy()
    kl_seconds = time.time() - t0
    same = Path(a.save).resolve() == Path(a.start).resolve() or env["save_sha256"] == ref_env["save_sha256"]
    if same and float(np.abs(kl).max()) > START_SELF_KL:
        raise SystemExit(f"the start against itself reads a KL of {np.abs(kl).max():.3g} nats a map: refused")
    tok = RM._tokenizer(a, env)
    C, ignore = MP.task_classes()
    truth = MP.Truth()
    maps = np.stack([MP.decode(tok, codes[i]) for i in range(len(views))]).astype(np.int64)   # (n, K, H, W)
    labels = np.stack([truth.served(int(s), 0) for s in sids]).astype(np.int64)     # (n, H, W)
    counts = RW.MapCounts.from_npz(a.counts, ignore)
    hit, fa = counts.weights()
    cnt = RW.seg_counts(maps, labels, C, ignore)
    R = RW.map_reward(cnt, hit, fa)
    vc = RW.seg_counts(RW.map_vote(maps, C)[:, None], labels, C, ignore)[:, 0]
    tp, fp, fn = (vc.sum(0)[:, i].astype(np.float64) for i in range(3))
    U = tp + fp + fn
    ok = (U > 0) & (np.arange(C) != (ignore if ignore is not None else -1))
    vote_miou = float(100 * (tp[ok] / U[ok]).mean())
    all_sids = [int(s) for s in ds.views.set_index("sample_idx").loc[order, "sample_id"].groupby(level=0).first()]
    rare7 = MP.rare_classes(truth, all_sids, C, ignore)
    nv = labels != ignore                                                        # (n, H, W)
    nvK = np.broadcast_to(nv[:, None], maps.shape)
    w_all = np.bincount(maps.ravel(), minlength=C)[:C].astype(np.int64)
    w_nv = np.bincount(maps[nvK].ravel(), minlength=C)[:C].astype(np.int64)
    t_nv = np.bincount(labels[nv].ravel(), minlength=C)[:C].astype(np.int64)
    agree = (maps == maps[:, :1]).all(1)                                         # (n, H, W)
    share = lambda w, cls: float(w[list(cls)].sum() / w.sum())                    # noqa: E731
    doc = {"what": "Paper C flagship 2, M2's beside decode on training patches (eo/scripts/rl_m2_beside.py; "
                   "docs/plans/paper_c_rl.md §5, M2's implementation item 7)",
           "save": str(a.save), "save_weights_sha256": env["save_sha256"], "start": str(a.start),
           "start_weights_sha256": ref_env["save_sha256"], "is_start": bool(same), "init_from": str(a.init_from),
           "counts": str(a.counts), "counts_sha256": RW.sha256_file(a.counts), "n": int(len(views)), "k": a.k,
           "seed": a.seed, "batch": a.batch, "view": 0, "draw": f"default_rng({M0_SEED}).permutation({N_PINNED})[:{a.n}]",
           "precision": a.precision, "device": env["dev_name"], **chk, "kl_seconds": kl_seconds,
           "rare7": rare7.tolist(), "m0_rare7": M0_RARE7,
           "rare7_share_written_all_px": share(w_all, rare7), "rare7_share_written_nonvoid_px": share(w_nv, rare7),
           "rare7_share_truth_nonvoid_px": share(t_nv, rare7),
           "m0rare7_share_written_nonvoid_px": share(w_nv, M0_RARE7), "m0rare7_share_truth_nonvoid_px": share(t_nv, M0_RARE7),
           "written_px_all": w_all.tolist(), "written_px_nonvoid": w_nv.tolist(), "truth_px_nonvoid": t_nv.tolist(),
           "disagree_share_nonvoid": float(1 - agree[nv].mean()), "disagree_share_all": float(1 - agree.mean()),
           "kl_per_map_mean": float(kl.mean()), "kl_per_map_median": float(np.median(kl)),
           "kl_per_map_max": float(kl.max()), "kl_guard": 20.0, "logp_per_map_mean": float(logp.mean()),
           "vote_miou_points": vote_miou, "mean_reward": float(R.mean()), "tokenizer": tok.frozen,
           "labels": {"root": truth.root, "sha256": truth.labels_sha256}}
    RM.write_once(Path(a.out), {"codes": res["codes"], "maps": maps.astype(np.uint8), "kl": kl, "logp": logp, "R": R,
                                "sample_idx": sidx, "sample_id": sids, "view": views}, doc)
    print(json.dumps({k: doc[k] for k in ("save", "is_start", "rare7_share_written_nonvoid_px",
                                          "rare7_share_truth_nonvoid_px", "disagree_share_nonvoid", "kl_per_map_mean",
                                          "vote_miou_points", "mean_reward")}))
    return 0


def cmd_table(a) -> int:
    rows = []
    for j in sorted(Path(a.dir).glob("*.json")):
        d = json.loads(j.read_text())
        rows.append((j.stem, d))
    keys = ("rare7_share_written_nonvoid_px", "rare7_share_truth_nonvoid_px", "rare7_share_written_all_px",
            "disagree_share_nonvoid", "disagree_share_all", "kl_per_map_mean", "vote_miou_points", "mean_reward")
    print("name".ljust(28) + "".join(k[:14].rjust(16) for k in keys))
    for name, d in rows:
        print(name.ljust(28) + "".join(f"{d[k]:16.4f}" for k in keys))
    return 0


def cmd_logs(a) -> int:
    """The in-training beside reads (item 7's first part) from a stamp directory's runs/<run>/ records: per epoch of 37
    updates, the 7 rarest classes' share of the pixels the run's samples wrote (the trainer's measure, all pixels), the
    mean logged reward, the KL a map (mean, last) and the guard's statistic (max) against the limit, the on-policy gap;
    beside the truth's share over the 1,200 training patches (all pixels and non-void pixels; a dihedral view keeps a
    patch's class counts) and the start's: its update-1 samples (the policy is the start there) and its counts decode
    (all 1,200 in their epoch-0 views; non-void pixels, as seg_counts counts)."""
    from eo.rl import maps as MP
    d = Path(a.dir)
    C, ignore = MP.task_classes()
    truth = MP.Truth()
    out = {"dir": str(d), "runs": {}}
    rare7 = None
    for rd in sorted((d / "runs").glob("*")):
        up = rd / "rl_updates.jsonl"
        rec = json.loads((rd / "rl_record.json").read_text()) if (rd / "rl_record.json").exists() else None
        if not up.exists() or rec is None:
            ts = json.loads((rd / "trainer_state.json").read_text()) if (rd / "trainer_state.json").exists() else {}
            out["runs"][rd.name] = {"rl_log": False, "global_step": ts.get("global_step")}
            continue
        L = [json.loads(x) for x in up.read_text().splitlines() if x.strip()]
        r7 = np.asarray(rec["rare7"], np.int64)
        if rare7 is not None and not np.array_equal(r7, rare7):
            raise SystemExit(f"{rd.name}'s rare 7 {r7.tolist()} differ from {rare7.tolist()}")
        rare7 = r7
        ep = {}
        for e in range((len(L) + 36) // 37):
            u = L[37 * e: 37 * (e + 1)]
            w = np.sum([x["written_px"] for x in u], 0)
            ep[e + 1] = {"updates": [u[0]["update"], u[-1]["update"]], "rare7_share_written": float(w[r7].sum() / w.sum()),
                         "reward": float(np.mean([x["reward"] for x in u])),
                         "kl_mean": float(np.mean([x["kl"] for x in u])), "kl_last": float(u[-1]["kl"]),
                         "guard_stat_max": float(max(x["kl_guard_stat"] for x in u)),
                         "onpolicy_mean": float(np.mean([x["onpolicy_abs_dlogp"] for x in u])),
                         "onpolicy_max": float(max(x["onpolicy_max_abs_dlogp"] for x in u))}
        w1 = np.asarray(L[0]["written_px"])
        out["runs"][rd.name] = {"rl_log": True, "control": rec.get("control"), "kl_guard": rec.get("kl_guard"),
                                "updates": len(L), "tripped": (rd / "kl_guard.json").exists(),
                                "update1_rare7_share_written (the start)": float(w1[r7].sum() / w1.sum()),
                                "first": {k: L[0][k] for k in ("reward", "kl", "kl_guard_stat")},
                                "last": {k: L[-1][k] for k in ("update", "reward", "kl", "kl_guard_stat")},
                                "guard_stat_max": float(max(x["kl_guard_stat"] for x in L)), "epochs": ep,
                                "seconds_per_update_median": float(np.median(np.diff([x["time"] for x in L])))
                                if len(L) > 1 else None}
    if rare7 is not None:
        import pandas as pd
        v = pd.read_parquet(Path(a.seg_root) / "pastis" / "tok" / "views.parquet")
        t = v[(v.split == "train") & (v.in_pinned == True)]                              # noqa: E712
        sids = sorted({int(x) for x in t.sample_id})
        px_all, px_nv = np.zeros(C + 1, np.int64), np.zeros(C + 1, np.int64)
        for s in sids:
            lab = truth.label(s).ravel().astype(np.int64)
            px_all += np.bincount(lab, minlength=C + 1)[: C + 1]
            px_nv += np.bincount(lab[lab != ignore], minlength=C + 1)[: C + 1]
        out["truth_1200"] = {"patches": len(sids), "rare7": rare7.tolist(),
                             "rare7_share_all_px": float(px_all[rare7].sum() / px_all.sum()),
                             "rare7_share_nonvoid_px": float(px_nv[rare7].sum() / px_nv.sum())}
        for seed in (42, 43):
            cf = Path(a.counts_dir) / f"counts_s{seed}.npz"
            if cf.exists():
                sc = np.load(cf)["sample_counts"]                                       # (n, K, C, 3)
                w = (sc[..., 0] + sc[..., 1]).sum((0, 1))
                out[f"start_s{seed}_counts_decode"] = {"n": int(sc.shape[0]),
                                                       "rare7_share_written_nonvoid_px": float(w[rare7].sum() / w.sum())}
    txt = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("decode")
    x.add_argument("--save", required=True)
    x.add_argument("--start", required=True)
    x.add_argument("--init-from", required=True)
    x.add_argument("--counts", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--config", default=RM.CONFIG)
    x.add_argument("--seg-root", default=str(RM.SEG_ROOT))
    x.add_argument("--tokenizer-root", default=None)
    x.add_argument("--precision", choices=("fp32",), default="fp32")
    x.add_argument("--n", type=int, default=128)
    x.add_argument("--k", type=int, default=8)
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--batch", type=int, default=16)
    x.add_argument("--kl-batch", type=int, default=2)
    x.add_argument("--override", action="append", default=[])
    x = sub.add_parser("table")
    x.add_argument("--dir", required=True)
    x = sub.add_parser("logs")
    x.add_argument("--dir", required=True, help="a pulled stamp directory: runs/<run>/{rl_record.json,rl_updates.jsonl}")
    x.add_argument("--counts-dir", default="/data/enric/reports/paper_c/rl/m2")
    x.add_argument("--seg-root", default=str(RM.SEG_ROOT))
    x.add_argument("--out", default=None)
    a = ap.parse_args()
    return {"decode": cmd_decode, "table": cmd_table, "logs": cmd_logs}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
