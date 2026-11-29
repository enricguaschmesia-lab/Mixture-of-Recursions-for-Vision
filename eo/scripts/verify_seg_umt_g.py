#!/usr/bin/env python
"""A2 universal map tokenizer, gates ZG1 and ZG2 (docs/plans/a2_universal_map_tokenizer.md, "G", pre-registered
2026-11-29): the generalisation tests, each check with a deliberately broken control that must fail it. `a2seg`.

  ZG1a  lo12's draw (umt_lo_train with step1_B_train's Data, --comp 17,0,15) holds PASTIS and LULC maps and no CloudSen12
        map, over 50 draws. Control: --comp 17,1,15 draws a CloudSen12 map at once; and umt_lo_train.check refuses it.
  ZG1b  the wrapped monitor's mean is the PASTIS-LULC mean: moving CloudSen12's monitor value moves nothing, moving
        PASTIS's moves it. Control: step1_B_train's own monitor mean moves with CloudSen12.
  ZG1c  lo12's command, parsed by step1_B_train's own parser, equals b224_4375_long's recorded arguments in every key
        but run, comp and out_root. Control: the same command with a stray --lr 4e-4 differs in lr too.
  ZG1s  a smoke of umt_lo_train on the GTX Titan X (fp16, 30 steps, monitor reads at 20 and 30): held_out.json, the
        draws' comp, every monitor record's mean over PASTIS and LULC, CloudSen12 read and logged, curves.png written.
  ZG1d  after the tokenizer: the alias b4375l12_224 (spec, the slot = b4375_224's ids), the frozen record (band heldout,
        CloudSen12 held out, the nearest rule, Step 1's palette hash). Controls: a moved weight byte, code 4,375 refused.
  ZG1e  (a2seg, GPU) CloudSen12's MAP_b4375l12_224: train and val views, no test; 32 maps re-encoded equal (control k + 1);
        the val ceiling through the scorer = the frozen record's within 1e-4 (control: the tokens one tile off).
  ZG1f  (.venv) eo_seg/umt_c12_lo12 differs from s70j3_c12_b4375 in exactly seg.arm. Control: a stray key.
  ZG1g  (.venv) G1's sequences = C196's inputs, positions, label mask and BO_MAP, with lo12's codes in the same ids.
        Control: C196's own codes are not lo12's.
  ZG1p  (.venv, CPU) two steps through pretrain.py on R0's base. Control: max_length 395 is refused.
  ZG2a  (a2seg) KuroSiwo's sources and index: split counts, 8 dihedral train views a sample and val at k = 0, no test
        view, 4 input rows a view in order; val samples = U3's rows. Control: a test row is refused, a train row reads.
  ZG2b  (a2seg, GPU) stored S1GRD and DEM tokens = a re-encode by the contract (two train samples' 8 views, two val views,
        a sample whose DEM carries nodata). Controls: linear SAR, the raw DEM with its nodata, the dihedral k + 1 differ.
  ZG2c  (a2seg, GPU) MAP_b4375_224 complete, Step 1's palette hash, KuroSiwo's assignment; a train sample's 8 maps
        re-encoded equal (control k + 1); the val tokens' ceiling through eo.eval.seg.score = U3's within 1e-4 (control:
        the tokens one view off).
  ZG2d  the palette hash stays Step 1's (= diag_B_b224_4375_long's record) with KuroSiwo outside it. Control: hashing
        every task gives another hash.
  ZG2e  (.venv) the sequences: the view's own four rows in order, ids = stored tokens + offsets, positions 0-989, labels
        on the codes and EO_MAP (793-989); wrong and prior as specified. Control: pre_1 and post swapped fails.
  ZG2f  (.venv) eo_seg/umt_kurosiwo differs from s52_cloudsen12 in exactly seg.task, seg.frames, seg.arm, max_length.
        Control: a stray key.
  ZG2p  (.venv, CPU) two steps through pretrain.py on R0's base. Control: max_length 989 is refused.

    python eo/scripts/verify_seg_umt_g.py --only ZG1a,ZG1b,ZG1c [--out /data/enric/reports/a2_seg/umt/g1/gate_cpu.json]
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

OUT = Path("/data/enric/reports/a2_seg/umt")
B_LONG = Path("/data/enric/reports/a2_seg/step1/B/rcp/b224_4375_long/config.json")
#: b224_4375_long's command (umt/submit_u.sh's TRAIN line; argparse keeps each key's last value)
TRAIN_LONG = ("--size 224 --levels 7,5,5,5,5 --comp 12,10,10 --lr 5e-4 --warmup 2000 --ema 0.9995 --pastis-mosaic 0.5 "
              "--eval-every 2500 --min-stable 30000 --max-stable 150000 --plateau-gain 0.003 --decay-frac 0.2 "
              "--min-decay 8000 --precision bf16 --data-gpu --expect-gpu A100 --min-stable 45000 --plateau-gain 0.0015 "
              "--max-stable 100000")
TRAIN_LO12 = TRAIN_LONG.replace("--comp 12,10,10", "--comp 17,0,15")
RESULTS: dict = {}


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS[name] = {"pass": bool(ok), "detail": detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def zg1a() -> None:
    import torch  # noqa: F401
    from eo.experiments.segmentation import step1_B_train as BT
    from eo.experiments.segmentation import umt_lo_train as U
    comp = {"pastis": 17, "cloudsen12": 0, "lulc": 15}
    d = BT.Data(comp, 0, "cpu")
    seen = {}
    for _ in range(50):
        for k, v in d.draw().items():
            seen[k] = seen.get(k, 0) + len(v)
    ok = set(seen) == {"pastis", "lulc"} and seen["pastis"] == 50 * 17 and seen["lulc"] == 50 * 15
    ctl = BT.Data({"pastis": 17, "cloudsen12": 1, "lulc": 15}, 0, "cpu").draw()
    ctl_fails = "cloudsen12" in ctl and len(ctl["cloudsen12"]) == 1
    try:
        U.check(("cloudsen12",), ["--comp", "17,1,15"])
        refused = False
    except SystemExit:
        refused = True
    keep = U.check(("cloudsen12",), shlex.split(TRAIN_LO12))
    record("ZG1a", ok and ctl_fails and refused and keep == ("pastis", "lulc"),
           f"50 draws at 17,0,15: {seen}; control 17,1,15 draws CloudSen12 {ctl_fails}; check refuses it {refused}; "
           f"training datasets {keep}")


def zg1b() -> None:
    from eo.experiments.segmentation import umt_lo_train as U

    def stub(vals):
        def fn(ema, run, step, batch):
            out = {d: {"nearest": {"mIoU": v}, "vote": {"mIoU": v - 0.01}} for d, v in vals.items()}
            out["mean_nearest"] = float(np.mean(list(vals.values())))
            out["mean_vote"] = float(np.mean([v - 0.01 for v in vals.values()]))
            return out
        return fn
    base = {"pastis": 0.88, "cloudsen12": 0.96, "lulc": 0.93}
    moved_c = dict(base, cloudsen12=0.50)
    moved_p = dict(base, pastis=0.80)
    w = lambda v: U.wrap_monitor(stub(v), ("pastis", "lulc"), ("cloudsen12",))(None, "x", 0, 1)
    a, c, p = w(base), w(moved_c), w(moved_p)
    ok = (abs(a["mean_nearest"] - (0.88 + 0.93) / 2) < 1e-12 and a["mean_nearest"] == c["mean_nearest"]
          and p["mean_nearest"] != a["mean_nearest"] and a["cloudsen12"]["nearest"]["mIoU"] == 0.96
          and abs(a["mean_nearest_all"] - np.mean(list(base.values()))) < 1e-12)
    raw_a, raw_c = stub(base)(None, "x", 0, 1), stub(moved_c)(None, "x", 0, 1)
    ctl_fails = raw_a["mean_nearest"] != raw_c["mean_nearest"]
    record("ZG1b", ok and ctl_fails,
           f"wrapped mean {a['mean_nearest']:.4f} (CloudSen12 moved: {c['mean_nearest']:.4f}; PASTIS moved: "
           f"{p['mean_nearest']:.4f}); CloudSen12 still logged {a['cloudsen12']['nearest']['mIoU']}; control: "
           f"step1_B_train's mean moves with CloudSen12 ({raw_a['mean_nearest']:.4f} -> {raw_c['mean_nearest']:.4f})")


class _Got(Exception):
    pass


def parsed(train: str, run: str, out_root: str) -> dict:
    """step1_B_train's own parser on a command (its main() stopped at parse_args)."""
    import argparse as ap_
    from eo.experiments.segmentation import step1_B_train as BT
    orig = ap_.ArgumentParser.parse_args

    def grab(self, args=None, namespace=None):
        raise _Got(orig(self, args, namespace))
    argv0 = sys.argv
    ap_.ArgumentParser.parse_args = grab
    sys.argv = ["step1_B_train", "--run", run, "--out-root", out_root] + shlex.split(train)
    try:
        BT.main()
    except _Got as g:
        return vars(g.args[0])
    finally:
        ap_.ArgumentParser.parse_args = orig
        sys.argv = argv0
    raise RuntimeError("step1_B_train.main did not parse")


def zg1c() -> None:
    rec = json.loads(B_LONG.read_text())["args"]
    lo = parsed(TRAIN_LO12, "b224_4375_lo12", "/x/out/u")
    diff = sorted(k for k in set(rec) | set(lo) if rec.get(k) != lo.get(k))
    ok = diff == ["comp", "out_root", "run"] and lo["comp"] == "17,0,15" and rec["comp"] == "12,10,10"
    ctl = parsed(TRAIN_LO12 + " --lr 4e-4", "b224_4375_lo12", "/x/out/u")
    cdiff = sorted(k for k in set(rec) | set(ctl) if rec.get(k) != ctl.get(k))
    record("ZG1c", ok and cdiff != diff and "lr" in cdiff,
           f"lo12 against b224_4375_long's recorded args differs in {diff}; control (+ --lr 4e-4) differs in {cdiff}")


def zg1s() -> None:
    """A real smoke of the module on the GTX Titan X through the shared lock."""
    run = f"lo12smk_{time.strftime('%Y%m%d_%H%M%S')}"
    root = OUT / "g1" / "smoke"
    root.mkdir(parents=True, exist_ok=True)
    smoke = ("--size 224 --levels 7,5,5,5,5 --comp 17,0,15 --lr 5e-4 --warmup 10 --ema 0.9995 --pastis-mosaic 0.5 "
             "--eval-every 20 --min-stable 20 --max-stable 40 --plateau-gain 0.003 --decay-frac 0.2 --min-decay 10 "
             "--max-steps 30 --precision fp16 --expect-gpu 'GTX TITAN X'")
    cmd = (f"cd {REPO} && export CUDA_DEVICE_ORDER=PCI_BUS_ID && export CUDA_VISIBLE_DEVICES=$(.venv/bin/python -m "
           f"eo.train.gpu titanx) && source /data/enric/miniforge3/etc/profile.d/conda.sh && conda activate a2seg && "
           f"flock /data/enric/reports/temporal/step9/.titanx.lock timeout -s ABRT 1800 python -X faulthandler -u -m "
           f"eo.experiments.segmentation.umt_lo_train --held-out cloudsen12 --run {run} --out-root {root} {smoke}")
    log = root / f"{run}.log"
    with open(log, "w") as fh:
        rc = subprocess.call(["bash", "-lc", cmd], stdout=fh, stderr=subprocess.STDOUT)
    out = root / run
    ok, why = rc == 0, [f"rc {rc}"]
    try:
        ho = json.loads((out / "held_out.json").read_text())
        cfg = json.loads((out / "config.json").read_text())
        cur = json.loads((out / "curves.json").read_text())
        evs = cur["evals"]
        means = [(e["step"], e["monitor"]["mean_nearest"],
                  float(np.mean([e["monitor"][d]["nearest"]["mIoU"] for d in ("pastis", "lulc")])),
                  e["monitor"]["cloudsen12"]["nearest"]["mIoU"]) for e in evs]
        ok &= ho["held_out"] == ["cloudsen12"] and ho["monitor_mean_over"] == ["pastis", "lulc"]
        ok &= cfg["data"]["comp"] == {"pastis": 17, "cloudsen12": 0, "lulc": 15}
        ok &= len(evs) >= 2 and all(abs(m - k) < 1e-12 for _, m, k, _ in means)
        ok &= all("cloudsen12" not in r["loss"] for r in cur["train"])
        ok &= (out / "curves.png").exists()
        why += [f"held_out {ho}", f"comp {cfg['data']['comp']}",
                f"monitor (step, mean, PASTIS-LULC mean, CloudSen12) {[(s, round(m, 4), round(k, 4), round(c, 4)) for s, m, k, c in means]}",
                f"curves.png {(out / 'curves.png').exists()}"]
    except Exception as e:  # noqa: BLE001
        ok = False
        why.append(f"{type(e).__name__}: {e}")
    record("ZG1s", ok, "; ".join(why) + f" (log {log})")


# ====================================================================================== G2: KuroSiwo
KS_ROOT = Path("/data/enric/data/geobench2/kurosiwo/tok")
U3_CEIL = 0.9677755559384027                      # U3's read.json, arms/b4375_224/ceiling
R0_BASE = Path("/data/enric/runs/pretrain/a2_seg/base/b10cltrxnc_ext_map_nc_ckpt33000")
PALETTE_SHA = "02605308c34bff172f63c6441203e00393028b85243fc9669ad3da9243110cfe"   # Step 1's, in every frozen record
KS_ORDER = ("dem", "pre_1", "pre_2", "post")


def zg2a() -> None:
    """(a2seg) The sources and the index: counts, views, input rows, the test split refused."""
    from eo.geobench import sources as S, views as V
    t = S.kurosiwo_table()
    counts = {k: int(n) for k, n in t.groupby("split").size().items()}
    ix = V.load("kurosiwo")
    v, x = ix["views"], ix["inputs"]
    tr, va = v[v.split == "train"], v[v.split == "val"]
    ks_ok = bool(tr.groupby("sample_idx").k.apply(lambda s_: sorted(s_.tolist()) == list(range(8))).all())
    frames = x.groupby("view").frame.apply(tuple)
    ok = (counts == S.COUNTS["kurosiwo"] and set(v.split) == {"train", "val"} and len(tr) == 32000 and len(va) == 1000
          and ks_ok and bool((va.k == 0).all()) and len(x) == 4 * len(v) and bool((frames == KS_ORDER).all())
          and va.sample_idx.tolist() == list(range(4000, 5000)))
    try:
        S.kurosiwo_sample(int(t[t.split == "test"].idx.iloc[0]))
        refused = False
    except PermissionError:
        refused = True
    ctl = S.kurosiwo_sample(int(tr.sample_idx.iloc[0]))
    record("ZG2a", ok and refused and ctl["post"].shape == (2, 224, 224),
           f"splits {counts}; views train {len(tr)} (8 dihedral each: {ks_ok}), val {len(va)} at k = 0, test none; "
           f"4 input rows a view in order {bool((frames == KS_ORDER).all())}; val samples = U3's rows 4000-4999; a test row "
           f"refused {refused}; control: a train row reads")


def _encode_rows(rows, views, transform=None):
    """Re-encode input rows of one modality as tokenize_kurosiwo does; `transform` breaks the contract (controls)."""
    import torch
    from eo.geobench import kurosiwo as K, s2 as G, sources as S
    from tokenize_kurosiwo import encode_fixed
    from eo.terramesh_tok import tokenizers as T
    mod = rows.modality.iloc[0]
    assert (rows.modality == mod).all()
    xs = []
    for r in rows.itertuples():
        vv = views.loc[r.view]
        smp = S.kurosiwo_sample(int(vv.sample_idx))
        a = K.physical(smp, r.frame) if transform is None else transform(smp, r.frame)
        xs.append(G.dihedral(a, int(vv.k)))
    z, _ = K.encoder_input(np.stack(xs), mod)
    tok = _TOK.setdefault(mod, T.build(mod, "cuda"))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    return encode_fixed(tok, z.to("cuda"))


_TOK: dict = {}


def zg2b() -> None:
    """(a2seg, GPU) Input tokens: re-encodes equal the stored ones; controls: linear SAR, the raw DEM, k + 1."""
    from eo.geobench import kurosiwo as K, s2 as G, sources as S, views as V
    sys.path.insert(0, str(REPO / "eo" / "scripts"))
    ix = V.load("kurosiwo")
    views, x = ix["views"].set_index("view"), ix["inputs"]
    s1 = np.load(KS_ROOT / "S1GRD_tok224" / "tokens.npy", mmap_mode="r")
    dm = np.load(KS_ROOT / "DEM_tok224" / "tokens.npy", mmap_mode="r")
    rng = np.random.default_rng(3)
    trs = ix["views"][ix["views"].split == "train"].sample_idx.unique()
    nod = None
    for sidx in rng.permutation(trs)[:400]:                    # a sample whose DEM carries nodata
        if (S.kurosiwo_sample(int(sidx))["dem"] < K.DEM_NODATA_BELOW).any():
            nod = int(sidx)
            break
    pick = [int(trs[0]), int(rng.choice(trs))]
    vsel = ix["views"][ix["views"].sample_idx.isin(pick)].view.tolist() + \
        ix["views"][ix["views"].split == "val"].view.iloc[[0, 500]].tolist()
    rows = x[x.view.isin(vsel)]
    r1, rd = rows[rows.modality == "S1GRD"], rows[rows.modality == "DEM"]
    e1, ed = _encode_rows(r1, views), _encode_rows(rd, views)
    eq1 = float((e1 == np.asarray(s1[r1.row.values])).mean())
    eqd = float((ed == np.asarray(dm[rd.row.values])).mean())
    lin = _encode_rows(r1, views, transform=lambda smp, f: np.asarray(smp[f], np.float32))
    c_lin = float((lin == np.asarray(s1[r1.row.values])).mean())
    nd_rows = x[(x.view.isin(ix["views"][ix["views"].sample_idx == nod].view)) & (x.modality == "DEM")] if nod is not None else None
    if nd_rows is not None:
        e_nd = _encode_rows(nd_rows, views)
        raw = _encode_rows(nd_rows, views, transform=lambda smp, f: np.asarray(smp["dem"], np.float32))
        eq_nd = float((e_nd == np.asarray(dm[nd_rows.row.values])).mean())
        c_raw = float((raw == np.asarray(dm[nd_rows.row.values])).mean())
    else:
        eq_nd, c_raw = float("nan"), float("nan")
    kshift = r1[r1.view.isin(ix["views"][(ix["views"].sample_idx == pick[0])].view)]
    shifted = []
    for r in kshift.itertuples():
        vv = views.loc[r.view]
        smp = S.kurosiwo_sample(int(vv.sample_idx))
        shifted.append(G.dihedral(K.physical(smp, r.frame), (int(vv.k) + 1) % 8))
    from tokenize_kurosiwo import encode_fixed
    z, _ = K.encoder_input(np.stack(shifted), "S1GRD")
    c_k = float((encode_fixed(_TOK["S1GRD"], z.to("cuda")) == np.asarray(s1[kshift.row.values])).mean())
    ok = eq1 == 1.0 and eqd == 1.0 and eq_nd == 1.0
    ctl = c_lin < 0.05 and c_raw < 1.0 and c_k < 0.5
    record("ZG2b", ok and ctl and nod is not None,
           f"re-encoded = stored: S1GRD {eq1:.4f} ({len(r1)} rows), DEM {eqd:.4f} ({len(rd)}), the nodata sample {nod}'s "
           f"DEM {eq_nd:.4f}; controls: linear SAR {c_lin:.4f} equal, the raw DEM with its nodata {c_raw:.4f}, k + 1 "
           f"{c_k:.4f}")


def zg2c() -> None:
    """(a2seg, GPU) Map tokens: complete, re-encoded equal, the val ceiling = U3's; control: one view off."""
    import json as _j
    from eo.eval import seg as E
    from eo.geobench import s2 as G, sources as S, views as V
    from eo.maps import frozen, palette as P
    sys.path.insert(0, str(REPO / "eo" / "scripts"))
    from tokenize_maps import encode_maps
    d = KS_ROOT / "MAP_b4375_224"
    meta = _j.loads((d / "metadata.json").read_text())
    tok = np.load(d / "tokens.npy", mmap_mode="r")
    pres = np.load(d / "present.npy")
    views = V.load("kurosiwo")["views"]
    ok = (pres.all() and meta["n_views"] == len(views) and meta["arm"] == "b4375_224"
          and meta["palette_sha256"] == PALETTE_SHA and meta["assignment"] == [10, 11, 1, 12])
    tk = frozen.load("b4375_224")
    # the control needs a map that a dihedral move changes (a uniform map, e.g. all No Water, is invariant)
    for sidx in views[views.split == "train"].sample_idx.unique():
        m = S.kurosiwo_sample(int(sidx))["mask"]
        if all(not np.array_equal(G.dihedral(m, k), G.dihedral(m, (k + 1) % 8)) for k in range(8)):
            break
    sel = views[views.sample_idx == int(sidx)]
    labs = np.stack([G.dihedral(S.kurosiwo_sample(int(r.sample_idx))["mask"], int(r.k)) for r in sel.itertuples()])
    re = encode_maps(tk, "kurosiwo", labs)
    eq = float((re == np.asarray(tok[sel.view.values])).mean())
    labs_k = np.stack([G.dihedral(S.kurosiwo_sample(int(r.sample_idx))["mask"], (int(r.k) + 1) % 8)
                       for r in sel.itertuples()])
    c_k = float((encode_maps(tk, "kurosiwo", labs_k) == np.asarray(tok[sel.view.values])).mean())
    va = views[views.split == "val"].reset_index(drop=True)
    codes = np.asarray(tok[va.view.values])
    r = E.score("kurosiwo", "b4375_224", codes, va, tok=tk)
    ceil = float(r["result"]["mIoU"])
    rc = E.score("kurosiwo", "b4375_224", np.roll(codes, 1, axis=0), va, tok=tk)
    c_ceil = float(rc["result"]["mIoU"])
    record("ZG2c", ok and eq == 1.0 and c_k < 0.9 and abs(ceil - U3_CEIL) < 1e-4 and c_ceil < 0.9,
           f"MAP_b4375_224 complete {bool(pres.all())}, palette {meta['palette_sha256'][:8]}, assignment "
           f"{meta['assignment']}; train sample {int(sidx)}'s 8 maps re-encoded equal {eq:.4f} (control k + 1: {c_k:.4f}); val "
           f"ceiling through eo.eval.seg.score {ceil:.6f} against U3's {U3_CEIL:.6f} (control, one view off: {c_ceil:.4f})")


def zg2d() -> None:
    """The palette hash every frozen record and map artifact checks is Step 1's; KuroSiwo is outside it."""
    import hashlib
    import json as _j
    from eo.maps import palette as P
    rec = P.palette_record()
    allt = {"colours": rec["colours"], "tasks": {k: {"assign": list(t.assign), "ignore": t.ignore,
                                                     "classes": list(t.class_names), "lulc_matches": t.lulc_matches}
                                                 for k, t in P.TASKS.items()}}
    sha_all = hashlib.sha256(_j.dumps(allt, sort_keys=True).encode()).hexdigest()
    fr = _j.loads(Path("/data/enric/reports/a2_seg/step1/frozen/diag_B_b224_4375_long/record.json").read_text())
    ok = rec["sha256"] == PALETTE_SHA == fr["palette_sha256"] and "kurosiwo" not in rec["tasks"] \
        and P.TASKS["kurosiwo"].assign == (10, 11, 1, 12)
    record("ZG2d", ok and sha_all != PALETTE_SHA,
           f"palette_record {rec['sha256'][:12]} = Step 1's {PALETTE_SHA[:12]} = diag_B_b224_4375_long's; KuroSiwo's "
           f"assignment {P.TASKS['kurosiwo'].assign}; control: hashing every task gives {sha_all[:12]}")


def _ks_expected(ds, v: int, rows=None) -> list:
    from eo.data import map_vocab as MV
    rows = ds.in_rows[v] if rows is None else rows
    out = []
    for mod, r in zip(("DEM", "S1GRD", "S1GRD", "S1GRD"), rows):
        info = ds.V.get_modality(mod)
        out += [info.bo_id] + (np.asarray(ds.by_mod[mod][r]).astype(np.int64) + info.codebook_offset).tolist() + [info.eo_id]
    return out + list(MV.LAYOUT.map_block("b4375_224", "kurosiwo", np.asarray(ds.maps[v]).astype(np.int64)))


def zg2e() -> None:
    """(.venv) The sequences: four blocks in order (each the view's own input rows), sequential positions, labels on the
    codes and EO_MAP only; prior and wrong as specified. Control: pre_1 and post swapped fails the check."""
    import pandas as pd
    import torch
    from eo.data import seg_dataset as SD
    x = pd.read_parquet(KS_ROOT / "inputs.parquet")
    probs, n = [], 0
    for split, batch in (("val", 1), ("train", 32)):
        ds = SD.SegDataset(SD.SegSpec("kurosiwo", "b4375_224", "dem_s1x3", split), max_length=990, seed=42, batch=batch)
        for v in [int(u) for u in ds.views.view.values[[0, 9, len(ds.views) // 2, len(ds.views) - 1]]]:
            s_ = ds.sequence(v)
            own = x[x.view == v].sort_values("row")
            rows_ok = own.frame.tolist() == list(KS_ORDER) and list(ds.in_rows[v]) == own.row.tolist()
            ids_ok = s_["input_ids"].tolist() == _ks_expected(ds, v)
            pos_ok = s_["position_ids"].tolist() == list(range(990))
            lab_ok = (s_["labels"] != -100).nonzero().flatten().tolist() == list(range(793, 990))
            n += 1
            if not (rows_ok and ids_ok and pos_ok and lab_ok and len(s_["input_ids"]) == 990):
                probs.append((split, v, rows_ok, ids_ok, pos_ok, lab_ok))
        if split == "val":
            v = int(ds.views.view.values[3])
            w = ds.derangement()[v]
            sw = ds.sequence(v, "wrong")["input_ids"].tolist()
            wrong_ok = sw[:792] == _ks_expected(ds, w)[:792] and sw[792:] == _ks_expected(ds, v)[792:] and w != v
            sp = ds.sequence(v, "prior")
            prior_ok = sp["input_ids"][:198].tolist() == _ks_expected(ds, v)[792:] and int(sp["position_ids"][0]) == 792
            swapped = ds.in_rows[v][[3, 1, 2, 0]]
            ctl = ds.sequence(v)["input_ids"].tolist() == _ks_expected(ds, v, swapped)
    record("ZG2e", not probs and n == 8 and wrong_ok and prior_ok and not ctl,
           f"{n} sequences (val and train): 990 tokens, the view's own 4 rows in order, ids = stored tokens + offsets, "
           f"positions 0-989, labels on 793-989; problems {probs[:3]}; wrong = another sample's inputs and the view's "
           f"map {wrong_ok}; prior = the map alone at 792 {prior_ok}; control (pre_1 and post swapped) matches {ctl}")


def _compose(name: str, overrides=()):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(REPO / "conf/pretrain_vision"), version_base=None):
        return compose(config_name=name, overrides=list(overrides))


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def _cfg_diff(a: str, b: str, extra=()) -> tuple:
    from omegaconf import OmegaConf
    cli = ["learning_rate=3e-3", "seed=42"]
    fa = _flat(OmegaConf.to_container(_compose(a, cli), resolve=False))
    fb = _flat(OmegaConf.to_container(_compose(b, cli + list(extra)), resolve=False))
    return {k for k in set(fa) | set(fb) if (k in fa) != (k in fb) or fa.get(k) != fb.get(k)}, fa, fb


def zg2f() -> None:
    """(.venv) The overlay differs from s52_cloudsen12 in exactly seg.task, seg.frames, seg.arm and max_length."""
    d, fa, fb = _cfg_diff("eo_seg/s52_cloudsen12", "eo_seg/umt_kurosiwo")
    want = {"seg.task", "seg.frames", "seg.arm", "max_length"}
    ok = d == want and fb["seg.task"] == "kurosiwo" and fb["seg.frames"] == "dem_s1x3" and fb["seg.arm"] == "b4375_224" \
        and fb["max_length"] == 990
    dc, _, _ = _cfg_diff("eo_seg/s52_cloudsen12", "eo_seg/umt_kurosiwo", ["weight_decay=0.01"])
    record("ZG2f", ok and dc != want, f"differs in {sorted(d)}; control (+ weight_decay) differs in {sorted(dc)}")


def _pretrain2(tag: str, cfg: str, extra: dict) -> dict:
    sys.path.insert(0, str(REPO / "eo" / "scripts"))
    import verify_seg_umt as VU
    ex = {"finetune.init_from": str(R0_BASE)}
    ex.update(extra)
    return VU._run(tag, cfg, ex)


def zg2p() -> None:
    """(.venv, CPU) Two steps of umt_kurosiwo through pretrain.py on R0's base; control: max_length 989 is refused."""
    import math
    A = _pretrain2("zg2p", "eo_seg/umt_kurosiwo", {})
    ok = (A["rc"] == 0 and "kurosiwo dem_s1x3 arm b4375_224" in A["line"] and "990 tokens" in A["line"]
          and len(A["losses"]) == 2 and all(math.isfinite(v) for v in A["losses"]))
    C_ = _pretrain2("zg2pctl", "eo_seg/umt_kurosiwo", {"max_length": "989"})
    refused = C_["rc"] != 0 and "max_length 989 < the 990 tokens" in C_["log"]
    record("ZG2p", ok and refused, f"exit {A['rc']}, losses {A['losses']}, {A['seconds']:.0f} s, '{A['line'][-120:]}'; "
           f"control max_length 989: exit {C_['rc']}, refused {refused}")


# ====================================================================================== G1 after the tokenizer
C12_ROOT = Path("/data/enric/data/geobench2/cloudsen12/tok")
LO, LO_ARM = "heldout_B_b224_4375_lo12", "b4375l12_224"


def zg1d() -> None:
    """The alias, its slot (= b4375_224's ids) and the frozen record; controls: a moved hash, code 4,375 refused."""
    import shutil
    import tempfile
    from eo.data import map_vocab as MV
    from eo.maps import frozen
    ok = (MV.spec(LO_ARM) == (4375, 196, 14) and MV.LAYOUT.slot(LO_ARM) == MV.LAYOUT.slot("b4375_224")
          and frozen.ALL[LO_ARM] == LO and not MV.layout_problems(MV.LAYOUT))
    sums = frozen.verify(LO_ARM)
    rec = frozen.record(LO_ARM)
    ok &= (rec["band"] == "heldout" and rec["held_out"]["held_out"] == ["cloudsen12"] and rec["n_codes"] == 4375
           and rec["tokens"] == 196 and rec["rule"] == {"rule": "nearest"} and rec["palette_sha256"] == PALETTE_SHA)
    tmp = Path(tempfile.mkdtemp(dir="/data/enric/reports/a2_seg/umt/g1"))
    shutil.copytree(frozen.FROZEN / LO, tmp / LO)
    for p in (tmp / LO).rglob("*"):                 # the frozen tree is read-only and copytree keeps its modes
        p.chmod(p.stat().st_mode | 0o200)
    w = [k for k in sums if k.startswith("weights/")][0]
    with open(tmp / LO / w, "r+b") as fh:
        fh.seek(1000)
        b = fh.read(1)
        fh.seek(1000)
        fh.write(bytes([b[0] ^ 1]))
    old = frozen.FROZEN
    frozen.FROZEN = tmp
    try:
        frozen.verify(LO_ARM)
        moved = False
    except RuntimeError:
        moved = True
    finally:
        frozen.FROZEN = old
        shutil.rmtree(tmp)
    try:
        MV.LAYOUT.map_block(LO_ARM, "cloudsen12", [4375] + [0] * 195)
        refused = False
    except (ValueError, AssertionError):
        refused = True
    record("ZG1d", ok and moved and refused,
           f"spec {MV.spec(LO_ARM)}, slot {MV.LAYOUT.slot(LO_ARM)} = b4375_224's {MV.LAYOUT.slot('b4375_224')}; record "
           f"band {rec['band']}, held out {rec['held_out']['held_out']}, {len(sums)} files verified; controls: a moved "
           f"weight byte refused {moved}, code 4,375 refused {refused}")


def zg1e() -> None:
    """(a2seg, GPU) MAP_b4375l12_224 on CloudSen12: every train and val view, no test; 32 maps re-encoded equal (control:
    k + 1); the val ceiling through the scorer = the frozen record's within 1e-4 (ceilings.json; control one view off)."""
    import json as _j
    import pandas as pd
    from eo.eval import seg as E
    from eo.geobench import s2 as G, sources as S
    from eo.maps import frozen
    sys.path.insert(0, str(REPO / "eo" / "scripts"))
    from tokenize_maps import encode_maps, view_labels
    d = C12_ROOT / f"MAP_{LO_ARM}"
    meta = _j.loads((d / "metadata.json").read_text())
    pres = np.load(d / "present.npy")
    tok = np.load(d / "tokens.npy", mmap_mode="r")
    v = pd.read_parquet(C12_ROOT / "views.parquet")
    cover = bool(pres[v.view.values[v.split.isin(["train", "val"])]].all()) and not pres[v.view.values[v.split == "test"]].any()
    tk = frozen.load(LO_ARM)
    sel = v[v.split == "train"].iloc[:24]
    sel = pd.concat([sel, v[v.split == "val"].iloc[:8]])
    eq = float((encode_maps(tk, "cloudsen12", view_labels("cloudsen12", sel)) == np.asarray(tok[sel.view.values])).mean())
    shifted = sel.assign(k=(sel.k + 1) % 8)
    c_k = float((encode_maps(tk, "cloudsen12", view_labels("cloudsen12", shifted)) ==
                 np.asarray(tok[sel.view.values])).mean())
    ce = _j.loads((OUT / "g1" / "ceilings.json").read_text())
    rec = frozen.record(LO_ARM)
    va = v[v.split == "val"].reset_index(drop=True)
    codes = np.asarray(tok[va.view.values])
    ctl = E.score("cloudsen12", LO_ARM, np.concatenate([codes[9:], codes[:9]]), va, tok=tk)["result"]["mIoU"]
    ok = (meta["arm"] == LO_ARM and meta["palette_sha256"] == PALETTE_SHA and cover and eq == 1.0 and c_k < 0.9
          and abs(ce["cloudsen12_scorer"] - rec["ceilings"]["cloudsen12"]) < 1e-4 and ctl < 0.85)
    record("ZG1e", ok, f"coverage train+val, no test: {cover}; 32 maps re-encoded equal {eq:.4f} (control k + 1: {c_k:.4f}); "
           f"val ceiling through the scorer {ce['cloudsen12_scorer']:.6f} against the frozen {rec['ceilings']['cloudsen12']:.6f} "
           f"(control, one tile off: {ctl:.4f})")


def zg1f() -> None:
    """(.venv) eo_seg/umt_c12_lo12 differs from s70j3_c12_b4375 in exactly seg.arm."""
    d, fa, fb = _cfg_diff("eo_seg/s70j3_c12_b4375", "eo_seg/umt_c12_lo12")
    ok = d == {"seg.arm"} and fb["seg.arm"] == LO_ARM and fa["seg.arm"] == "b4375_224"
    dc, _, _ = _cfg_diff("eo_seg/s70j3_c12_b4375", "eo_seg/umt_c12_lo12", ["weight_decay=0.01"])
    record("ZG1f", ok and dc != {"seg.arm"}, f"differs in {sorted(d)}; control (+ weight_decay) differs in {sorted(dc)}")


def zg1g() -> None:
    """(.venv) G1's sequences hold C196's inputs, positions and label mask bit for bit, with lo12's codes in the same ids
    (control: C196's own codes do not match lo12's stored tokens)."""
    import torch
    from eo.data import seg_dataset as SD
    bad, n, ctl = [], 0, []
    for want in ("eval", "train"):
        cl = _compose("eo_seg/umt_c12_lo12", ["learning_rate=3e-3", "seed=42"])
        cc = _compose("eo_seg/s70j3_c12_b4375", ["learning_rate=3e-3", "seed=42"])
        b = 32 if want == "train" else 1
        dl = SD.SegDataset(SD.spec_from_cfg(cl, want), max_length=396, seed=42, batch=b)
        dc = SD.SegDataset(SD.spec_from_cfg(cc, want), max_length=396, seed=42, batch=b)
        for v in [int(x) for x in dl.views.view.values[[0, 9, 100, len(dl.views) - 1]]]:
            s_, t_ = dl.sequence(v), dc.sequence(v)
            same = all(torch.equal(s_[k][:198], t_[k][:198]) for k in ("input_ids", "position_ids", "modality_ids"))
            same &= all(torch.equal(s_[k], t_[k]) for k in ("position_ids", "modality_ids", "attention_mask"))
            same &= torch.equal(s_["labels"] != -100, t_["labels"] != -100) and int(s_["input_ids"][198]) == int(t_["input_ids"][198])
            body = s_["input_ids"][199:395].numpy().astype(np.int64)
            codes = np.array_equal(body - dl.map_off, np.asarray(dl.maps[v]).astype(np.int64)) and dl.map_off == dc.map_off
            n += 1
            if not (same and codes):
                bad.append((want, v, same, codes))
            ctl.append(np.array_equal(t_["input_ids"][199:395].numpy().astype(np.int64) - dc.map_off,
                                      np.asarray(dl.maps[v]).astype(np.int64)))
    record("ZG1g", not bad and n == 8 and not all(ctl),
           f"{n} sequences: C196's inputs, positions, label mask and BO_MAP, lo12's codes in b4375_224's ids; problems "
           f"{bad[:3]}; control (C196's codes = lo12's stored tokens) {ctl}")


def zg1p() -> None:
    """(.venv, CPU) Two steps of umt_c12_lo12 through pretrain.py on R0's base; control: max_length 395 is refused."""
    import math
    A = _pretrain2("zg1p", "eo_seg/umt_c12_lo12", {})
    ok = (A["rc"] == 0 and f"arm {LO_ARM}" in A["line"] and "396 tokens" in A["line"] and len(A["losses"]) == 2
          and all(math.isfinite(v) for v in A["losses"]))
    C_ = _pretrain2("zg1pctl", "eo_seg/umt_c12_lo12", {"max_length": "395"})
    refused = C_["rc"] != 0 and "max_length 395 < the 396 tokens" in C_["log"]
    record("ZG1p", ok and refused, f"exit {A['rc']}, losses {A['losses']}, {A['seconds']:.0f} s, '{A['line'][-110:]}'; "
           f"control max_length 395: exit {C_['rc']}, refused {refused}")


CHECKS = {"ZG1a": zg1a, "ZG1b": zg1b, "ZG1c": zg1c, "ZG1s": zg1s, "ZG1d": zg1d, "ZG1e": zg1e, "ZG1f": zg1f,
          "ZG1g": zg1g, "ZG1p": zg1p,
          "ZG2a": zg2a, "ZG2b": zg2b, "ZG2c": zg2c, "ZG2d": zg2d, "ZG2e": zg2e, "ZG2f": zg2f, "ZG2p": zg2p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    names = a.only.split(",") if a.only else list(CHECKS)
    for n in names:
        try:
            CHECKS[n]()
        except Exception as e:  # noqa: BLE001
            record(n, False, f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev.update(RESULTS)
    out.write_text(json.dumps(prev, indent=1))
    n_pass = sum(v["pass"] for v in RESULTS.values())
    print(f"{n_pass}/{len(RESULTS)} pass -> {out}", flush=True)
    sys.exit(0 if n_pass == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
