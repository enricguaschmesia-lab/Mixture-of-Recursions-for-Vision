#!/usr/bin/env python
"""router-attn (MoR router inputs, 2026-12-15): M-A4c's routed map-cell CE per row for the router-attn arms, on any card,
and the read. `.venv` (workstation) or the mor-eo env (RCP pod). Notes and the reading rule (written before any run):
/data/enric/reports/paper_c/mor_router_inputs/notes/router-attn.md, §3.

    python router_attn_units.py run --tag ATTN42 --config eo_mor_mx/attn_mx --run-dir DIR --ckpt 3300 --out DIR
    python router_attn_units.py run --tag ATTN42 ... --attn-scale 0       # use check U2': the router's attention zeroed
    python router_attn_units.py run --tag U2 --config eo_mor_mx/u2_mx ...   # the table model (depths fixed by its table)
    python router_attn_units.py run --tag A42 --config eo_mor_mx/a_mx ... --sets pastis --check   # cross-card check
    python router_attn_units.py read --units DIR [DIR ...] --runs JSON     # CPU

The statistic is mor_ma4d_kv.py's (M-A4c's routed arm) unchanged: for each row of PASTIS (482), CloudSen12 (4,815) and
KuroSiwo (1,000) in thread1_mix.build_eval's map sets, the mean CE of the 196 map-cell predictions, the model's own
routing (a learned router through DepthOverride's `assign` mode with an all-zero assignment, as M-A4c ran it: the plain
forward's depths exactly, the gate moved by its 1e-4 margin, as in A's stored units; gate RA5), torch.manual_seed(42) at each set's start. A table model (U2) is keyed as the
trainer's evaluation keys it (depth_table.slot_key_for, draw_seed(seed, 'eval', index, 0)). fp32, TF32 off.
--check: the unit equals M-A4c's stored TITAN X unit (ma4c/units/A42_<ckpt>.npz, arm 0) to |mean diff| < 1e-4 per
set (the rule's cross-card check); recorded, exit 1 if not.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mor_ma4d_kv as K  # noqa: E402  (blocks_of, PATTERN, NC, SETS, boot, verdict, logged)

MA4C = Path("/data/enric/reports/paper_c/mor_meeting/ma4c/units")
MA4D = Path("/data/enric/reports/paper_c/mor_meeting/ma4d/units")


def cmd_run(a):
    import torch
    import torch.nn.functional as F
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from eo.scripts.eval_forgetting import build_temporal
    from eo.eval import teacher_forced as TF
    from eo.data import thread1_mix as TM
    from eo.train import depth_table as DT
    from verify_mor_mx_eval import compose_cfg
    out = Path(a.out)
    tag = f"{a.tag}_{a.ckpt}" + (f"_attn{a.attn_scale:g}" if a.attn_scale is not None else "") + ("_check" if a.check else "")
    path = out / f"{tag}.npz"
    if path.with_suffix(".json").exists():
        print("skip", path)
        return 0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    torch.manual_seed(42)
    model, cfg, loaded = build_temporal(a.config, str(Path(a.run_dir) / f"checkpoint-{a.ckpt}"), device=dev)
    model.float()
    layer = TF.find_mor_layers(model)[0]
    table = getattr(layer, "eo_table", None)
    ov = TF.install_override(model, "assign") if hasattr(layer, "mor_router") else None
    if a.attn_scale is not None:
        inner = getattr(layer.mor_router, "inner", layer.mor_router)
        if not hasattr(inner, "eo_attn_scale"):
            raise SystemExit(f"{a.config}: --attn-scale needs the attn_mlp router, the layer has {type(inner).__name__}")
        inner.eo_attn_scale = float(a.attn_scale)
    if ov is None and table is None:
        raise SystemExit("a random router without a table: not this script's (M-A4c's units hold R42/R43)")
    st = {}
    layer.register_forward_hook(lambda _m, _i, o: st.__setitem__(
        "depth", (o.token_expert_indices.detach() + 1).cpu().numpy().astype(np.int8)))
    sets = TM.build_eval(compose_cfg(a.config, ["thread1.replay.record=null"] + list(a.override or [])))
    meta = {"tag": a.tag, "ckpt": a.ckpt, "run_dir": str(a.run_dir), "config": a.config, "loaded": str(loaded),
            "attn_scale": a.attn_scale, "overrides": a.override, "table": table is not None, "repo": str(REPO), "torch": torch.__version__,
            "card": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "sets": {}}
    arrays = {}
    with torch.no_grad():
        for s in (a.sets.split(",") if a.sets else K.SETS):
            ts = time.time()
            ds = sets[s]
            torch.manual_seed(42)
            ce, dq, dsrc, mapids = [], [], [], []
            for i in range(len(ds)):
                mb = {k: ds[i][k] for k in ("input_ids", "attention_mask", "position_ids", "labels", "modality_ids")}
                if ov is not None:
                    ov.set_assignment(torch.zeros(mb["input_ids"].shape, dtype=torch.long))
                if table is not None:
                    layer.eo_table_slot = DT.slot_key_for(table, mb, mb["modality_ids"]).to(dev)
                    layer.eo_table_seed = DT.draw_seed(table["seed"], "eval", i, 0)
                h = model.model(**{k: mb[k].to(dev) for k in ("input_ids", "attention_mask", "position_ids")}).last_hidden_state
                d = st.pop("depth")
                rows = []
                for r in range(mb["input_ids"].shape[0]):
                    bl = K.blocks_of(mb["modality_ids"][r].numpy())
                    assert [k for k, _ in bl] == K.PATTERN[s], (s, [k for k, _ in bl])
                    mp = bl[-1][1]
                    valid = np.flatnonzero(mb["labels"][r, 1:].ne(-100).numpy())
                    assert np.array_equal(valid, np.arange(mp - 1, mp + K.NC)), (s, i, r)
                    rows.append((r, mp))
                    dq.append(d[r, mp - 1:mp - 1 + K.NC])
                    dsrc.append(np.stack([d[r, p:p + K.NC] for _, p in bl[:-1]]))
                    mapids.append(mb["input_ids"][r, mp:mp + K.NC].numpy().astype(np.int32))
                bi = torch.cat([torch.full((K.NC,), r) for r, _ in rows]).to(dev)
                qi = torch.cat([torch.arange(mp - 1, mp - 1 + K.NC) for _, mp in rows]).to(dev)
                tg = torch.cat([mb["labels"][r, mp:mp + K.NC] for r, mp in rows]).to(dev)
                hq = h[bi, qi]
                o = torch.cat([F.cross_entropy(model.lm_head(hq[k:k + 2048]).float(), tg[k:k + 2048], reduction="none")
                               for k in range(0, len(tg), 2048)])
                ce.append(o.view(len(rows), K.NC).cpu().numpy())
            if table is not None:
                layer.eo_table_slot = layer.eo_table_seed = None
            ce = np.concatenate(ce).astype(np.float32)
            arrays[f"{s}_ce"], arrays[f"{s}_dq"], arrays[f"{s}_dsrc"] = ce, np.stack(dq), np.stack(dsrc)
            arrays[f"{s}_mapids"] = np.stack(mapids)
            meta["sets"][s] = {"rows": int(len(ce)), "microbatches": len(ds), "seconds": round(time.time() - ts),
                               "mean_ce": float(ce.mean()),
                               "query_depth_share": [float((np.stack(dq) == k).mean()) for k in (1, 2, 3)],
                               "source_depth_share": [float((np.stack(dsrc) == k).mean()) for k in (1, 2, 3)]}
            print(tag, s, len(ce), "rows", meta["sets"][s]["seconds"], "s", f"{ce.mean():.6f}", flush=True)
    rc = 0
    if a.check:
        res = {}
        for s in meta["sets"]:
            with np.load(MA4C / f"A42_{a.ckpt}.npz") as z:
                ref = z[f"{s}_ce"][0]
            same = ref.shape == arrays[f"{s}_ce"].shape
            res[s] = {"mean_diff": float(arrays[f"{s}_ce"].mean() - ref.mean()) if same else None,
                      "max_abs_row": float(np.abs(arrays[f"{s}_ce"] - ref).max()) if same else None}
        ok = all(v["mean_diff"] is not None and abs(v["mean_diff"]) < 1e-4 for v in res.values())
        meta["cross_card_check"], meta["cross_card_pass"] = res, ok
        print("CROSS-CARD", "PASS" if ok else "FAIL", json.dumps(res), flush=True)
        rc = 0 if ok else 1
    meta["seconds"], meta["time"] = round(time.time() - t0), time.strftime("%Y-%m-%d %H:%M:%S")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print("wrote", path, f"{meta['seconds']} s", flush=True)
    return rc


# ---------------------------------------------------------------- the read (CPU), notes/router-attn.md §3
SAVES = (1980, 3300)
TASKS4 = ("ben", "pastis", "cloudsen12", "kurosiwo")
BASE_RUNS = {"A42": "/data/enric/runs/mor_ma1_weights/mxa_m1_s42_20261208_0325",
             "A43": "/data/enric/runs/mor_ma1_weights/mxa_m2_s43_20261208_1608",
             "R42": "/data/enric/runs/pretrain/phase3/mxr_m1_s42_20261208_1133",
             "R43": "/data/enric/runs/pretrain/phase3/mxr_m2_s43_20261208_2049",
             "U2": "/data/enric/runs/pretrain/phase3/mxu2_m2_s42_20261208_1613"}
BASE_SHARES = {"A42": "/data/enric/reports/mor_mix/m1/runs/mxa_m1_s42_20261208_0325/depth_shares.jsonl",
               "A43": "/data/enric/reports/mor_mix/m2/runs/mxa_m2_s43_20261208_1608/depth_shares.jsonl",
               "R42": "/data/enric/reports/mor_mix/m1/runs/mxr_m1_s42_20261208_1133/depth_shares.jsonl"}


def m1_of(lg):
    """(pooled task, single) from a save's logged eval losses."""
    return {"pooled": float(np.mean([lg[t] for t in TASKS4])), "single": float(lg["single"])}


def unit_rows(dirs, tag, c, s, suffix=""):
    for d in dirs:
        p = Path(d) / f"{tag}_{c}{suffix}.npz"
        if p.exists():
            with np.load(p) as z:
                return {k: z[f"{s}_{k}"] for k in ("ce", "dq", "dsrc", "mapids")}
    p = MA4C / f"{tag}_{c}.npz"
    if not suffix and p.exists():
        with np.load(p) as z:
            return {"ce": z[f"{s}_ce"][0], "dq": None, "dsrc": None, "mapids": z[f"{s}_mapids"]}
    p = MA4D / f"{tag}_{c}.npz"
    if not suffix and p.exists():
        with np.load(p) as z:
            return {k: z[f"{s}_{k}"] for k in ("ce", "dq", "dsrc", "mapids")}
    return None


def table_share(path, last=1):
    """Share of counted positions at their (stream, class) majority depth, over the last `last` updates."""
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    rows = [r for r in rows if "counts" in r][-last:]
    cnt = np.sum([np.asarray(r["counts"], dtype=np.int64) for r in rows], axis=0)
    tot = cnt.sum()
    return float(cnt.max(1).sum() / tot) if tot else None, cnt


def cmd_read(a):
    runs = json.loads(Path(a.runs).read_text())        # {"ATTN42": run dir (pulled), ...}
    units = list(a.units)
    res = {"rule": "notes/router-attn.md §3 (2026-12-15 15:58)", "runs": runs, "arms": {}}
    lg = {m: {c: K.logged(d, c) for c in SAVES} for m, d in {**BASE_RUNS, **runs}.items()}
    res["logged"] = lg
    base = {m: {c: m1_of(lg[m][c]) for c in SAVES} for m in BASE_RUNS}
    gaps = {c: {m: {"A": abs(base["A42"][c][m] - base["A43"][c][m]), "R": abs(base["R42"][c][m] - base["R43"][c][m])}
                for m in ("pooled", "single")} for c in SAVES}
    res["gaps_logged"] = gaps
    f4 = lambda d: f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
    L = ["# router-attn read", "", f"Rule: {res['rule']}. Units: {units}.", ""]
    for arm in ("ATTN", "ATTNB", "LATE"):       # ATTNB: attnb_mx (row_index batch), read by the same rule
        seeds = [s for s in (42, 43) if f"{arm}{s}" in runs]
        if not seeds:
            continue
        R = {"seeds": seeds}
        # validity
        val = {}
        for s in seeds:
            d = Path(runs[f"{arm}{s}"])
            ok = (d / "train_done.json").exists() and all(lg[f"{arm}{s}"][c] is not None and all(
                np.isfinite(v) for v in lg[f"{arm}{s}"][c].values()) for c in SAVES)
            val[s] = bool(ok)
        R["counts"] = val
        if not all(val.values()):
            R["answer"] = f"not read: a run does not count {val}"
            res["arms"][arm] = R
            L += [f"## {arm}: {R['answer']}", ""]
            continue
        N = {s: {c: m1_of(lg[f"{arm}{s}"][c]) for c in SAVES} for s in seeds}
        # M1 table and the seed-43 screen (3300)
        m1 = {}
        for c in SAVES:
            for m in ("pooled", "single"):
                e = {"N": {s: N[s][c][m] for s in seeds}, **{k: base[k][c][m] for k in base},
                     "gap_A": gaps[c][m]["A"], "gap_R": gaps[c][m]["R"]}
                for s in seeds:
                    e[f"d_A{s}"] = N[s][c][m] - base[f"A{s}"][c][m]
                    e[f"d_R{s}"] = N[s][c][m] - base[f"R{s}"][c][m]
                    e[f"d_U2_{s}"] = N[s][c][m] - base["U2"][c][m]
                m1[f"{c}/{m}"] = e
        R["m1"] = m1
        scr = {}
        for m in ("pooled", "single"):
            e, n = m1[f"3300/{m}"], N[42][3300][m]
            r4 = lambda v: round(v, 4)
            scr[m] = {"vsR": r4(n) < r4((e["R42"] + e["R43"]) / 2 - e["gap_R"]),
                      "vsA": r4(n) < r4((e["A42"] + e["A43"]) / 2 - e["gap_A"]),
                      "vsU": r4(n) < r4(e["U2"] - e["gap_A"])}
        R["screen"] = {"per_measure": scr, "pass": any((v["vsR"] and v["vsA"]) or v["vsU"] for v in scr.values())}
        # M2: per-row map CE
        m2, ids_ok = {}, True
        for t in K.SETS:
            T = {}
            for c in SAVES:
                rows = {m: unit_rows(units, m, c, t) for m in ("A42", "A43", "R42", "R43", "U2")}
                for s in seeds:
                    rows[f"N{s}"] = unit_rows(units, f"{arm}{s}", c, t)
                have = {m: r for m, r in rows.items() if r is not None}
                ref = have["A42"]["mapids"]
                for m, r in have.items():
                    if not np.array_equal(r["mapids"], ref):
                        ids_ok = False
                        raise SystemExit(f"{arm} {t} {c}: {m}'s map ids differ from A42's; not read")
                ce = {m: r["ce"].astype(np.float64).mean(1) for m, r in have.items()}
                e = {"mean": {m: float(v.mean()) for m, v in ce.items()},
                     "gap_A": abs(float(ce["A42"].mean() - ce["A43"].mean())),
                     "gap_R": abs(float(ce["R42"].mean() - ce["R43"].mean()))}
                for s in seeds:
                    if f"N{s}" not in ce:
                        continue
                    e[f"dA{s}"] = K.boot(ce[f"N{s}"] - ce[f"A{s}"])
                    e[f"dR{s}"] = K.boot(ce[f"N{s}"] - ce[f"R{s}"])
                    if "U2" in ce:
                        e[f"dU2_{s}"] = K.boot(ce[f"N{s}"] - ce["U2"])
                T[c] = e
            m2[t] = T
        R["m2"] = m2
        # verdict (needs both seeds)
        if seeds == [42, 43] and all(f"dA43" in m2[t][c] for t in K.SETS for c in SAVES):
            beats = lambda key, gap: {m: all(m1[f"{c}/{m}"][f"{key}{s}"] < -m1[f"{c}/{m}"][gap] for c in SAVES for s in seeds)
                                      for m in ("pooled", "single")}
            bR, bA = beats("d_R", "gap_R"), beats("d_A", "gap_A")
            bU = {m: all(m1[f"{c}/{m}"][f"d_U2_{s}"] < -m1[f"{c}/{m}"]["gap_A"] for c in SAVES for s in seeds)
                  for m in ("pooled", "single")}
            vt = {t: {"vs_A": K.verdict([m2[t][c][f"dA{s}"] for c in SAVES for s in seeds],
                                        [m2[t][c]["gap_A"] for c in SAVES for s in seeds]),
                      "vs_R": K.verdict([m2[t][c][f"dR{s}"] for c in SAVES for s in seeds],
                                        [m2[t][c]["gap_R"] for c in SAVES for s in seeds])} for t in K.SETS}
            useful = any(bR[m] and bA[m] for m in bR) and sum(v["vs_R"] == "helps" for v in vt.values()) >= 2
            R["verdict"] = {"m1_beats_R": bR, "m1_beats_A": bA, "m1_beats_U2": bU, "m2": vt,
                            "useful_input": useful, "beats_uniform": useful and any(bU.values())}
            R["answer"] = ("useful router input" + (", beats uniform depth 2" if R["verdict"]["beats_uniform"] else
                                                    ", does not beat uniform depth 2")) if useful else "not shown"
        else:
            R["answer"] = ("not shown at seed 42 (screen failed: no seed 43)" if not R["screen"]["pass"]
                           else "screen passed at seed 42; seed 43 pending")
        # use checks
        uc = {}
        for s in seeds:
            p = Path(runs[f"{arm}{s}"]) / "depth_shares.jsonl"
            if p.exists():
                uc[f"table_share_{s}"] = table_share(p)[0]
                uc[f"table_share_{s}_last33"] = table_share(p, 33)[0]
        for m, p in BASE_SHARES.items():
            uc[f"table_share_{m}"] = table_share(p)[0]
            uc[f"table_share_{m}_last33"] = table_share(p, 33)[0]
        if arm in ("ATTN", "ATTNB"):
            for s in seeds:
                ab = {}
                for t in K.SETS:
                    full, zero = unit_rows(units, f"{arm}{s}", 3300, t), unit_rows(units, f"{arm}{s}", 3300, t, "_attn0")
                    if full is None or zero is None:
                        continue
                    ab[t] = {"depth_changed_queries": float((full["dq"] != zero["dq"]).mean()),
                             "depth_changed_sources": float((full["dsrc"] != zero["dsrc"]).mean()),
                             "ce_zeroed_minus_full": float(zero["ce"].astype(np.float64).mean() - full["ce"].astype(np.float64).mean())}
                uc[f"attn_ablation_{s}"] = ab
        if seeds == [42, 43]:
            _, c42 = table_share(Path(runs[f"{arm}42"]) / "depth_shares.jsonl")
            _, c43 = table_share(Path(runs[f"{arm}43"]) / "depth_shares.jsonl")
            live = (c42.sum(1) > 0) & (c43.sum(1) > 0)
            uc["seed_agreement_majority_depth"] = float((c42[live].argmax(1) == c43[live].argmax(1)).mean())
        R["use_checks"] = uc
        res["arms"][arm] = R
        # markdown
        L += [f"## {arm}: **{R['answer']}**", "", f"Screen (3300, logged): {json.dumps(R['screen'])}", "",
              "| save | measure | " + " | ".join(f"{arm}{s}" for s in seeds) + " | A42 | A43 | R42 | R43 | U2 | gap A | gap R |",
              "|---|---|" + "---|" * (len(seeds) + 7)]
        for c in SAVES:
            for m in ("pooled", "single"):
                e = m1[f"{c}/{m}"]
                L.append(f"| {c} | {m} | " + " | ".join(f"{e['N'][s]:.4f}" for s in seeds) +
                         f" | {e['A42']:.4f} | {e['A43']:.4f} | {e['R42']:.4f} | {e['R43']:.4f} | {e['U2']:.4f} | "
                         f"{e['gap_A']:.4f} | {e['gap_R']:.4f} |")
        L += ["", "| task | save | gap A | gap R | " + " | ".join(f"Δ{k}{s} [CI]" for s in seeds for k in ("A", "R", "U2")) + " |",
              "|---|---|---|---|" + "---|" * (3 * len(seeds))]
        for t in K.SETS:
            for c in SAVES:
                e = m2[t][c]
                cells = [f4(e[k]) if k in e else "—" for s in seeds for k in (f"dA{s}", f"dR{s}", f"dU2_{s}")]
                L.append(f"| {t} | {c} | {e['gap_A']:.4f} | {e['gap_R']:.4f} | " + " | ".join(cells) + " |")
        L += ["", f"Use checks: {json.dumps(uc)}", ""]
    res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (out / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--config", required=True)
    r.add_argument("--run-dir", required=True)
    r.add_argument("--ckpt", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--sets", default=None)
    r.add_argument("--attn-scale", type=float, default=None)
    r.add_argument("--check", action="store_true")
    r.add_argument("--override", action="append", help="a hydra override for the eval sets' config (a site's data roots)")
    d = sub.add_parser("read")
    d.add_argument("--units", nargs="+", required=True, help="dirs holding this read's units (searched in order)")
    d.add_argument("--runs", required=True, help='JSON {"ATTN42": pulled run dir, ...}')
    d.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.exit(cmd_run(a) if a.cmd == "run" else cmd_read(a))


if __name__ == "__main__":
    main()
