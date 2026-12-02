#!/usr/bin/env python
"""A2 T1's gate (docs/plans/a2_segmentation.md, Step 7, "T1"): ZT1-ZT6, each check with a deliberately broken control
that must fail it. `a2seg` env; ZT2 on the GTX Titan X (the card that wrote the S2 and KuroSiwo input artifacts).

    python eo/scripts/verify_seg_t1.py cpu                          # ZT1, ZT4, ZT5, ZT6 (+ ZT3 from the ceiling reads)
    python eo/scripts/verify_seg_t1.py gpu --expect-gpu "GTX TITAN X"   # ZT2

  ZT1 the roots: 3,968 / 8,775 / 2,000 views, test only, the samples GEO-Bench-2's test ids; PASTIS's and CloudSen12's
      copied S2 rows equal Step 2's bit for bit. Control: a val view appended fails "test only".
  ZT2 the re-encodes: the first 64 new PASTIS S2 rows (k != 0) and 32 KuroSiwo samples' DEM and S1GRD rows equal a
      re-encode. Controls: PASTIS's rows encoded at k = 0; KuroSiwo's rows encoded one sample off.
  ZT3 the maps: t1_test_read.py ceiling's validity 2 and 5 pass for every task (its own control: one sample off).
  ZT4 the read's path: t1_test_read.py check passes (validity 1, with its control: labels one sample off).
  ZT5 the flag: SegDataset refuses the test root without allow_test; eval_seg.py's generate and cachecheck take
      --allow-test and pass it on. Control: with allow_test the same spec loads only test views.
  ZT6 the alpha table: t1_test_read.ALPHA equals what val chose in both halves for every model and measure.
      Control: an alpha chosen otherwise (the stack at 0.25) is refused.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo" / "scripts"))
sys.path.insert(0, str(REPO / "eo" / "experiments" / "segmentation"))

import t1_test_read as R                                     # noqa: E402
import t1_test_tokens as TT                                  # noqa: E402

OUT = R.OUT
COUNTS = {"pastis": 3968, "cloudsen12": 8775, "kurosiwo": 2000}


def zt1(views_override=None) -> dict:
    import step13_test_ceiling as S13
    from eo.geobench import sources as S
    out = {}
    for task in COUNTS:
        d = TT.tok(task)
        v = pd.read_parquet(d / "views.parquet") if views_override is None or task not in views_override \
            else views_override[task]
        ok_n = len(v) == COUNTS[task]
        ok_split = set(v.split) == {"test"}
        if task == "pastis":
            ids = set(int(x) for x in S13.pastis_labels(5)[1])
            got = set(int(x) for x in v.sample_id)
        elif task == "cloudsen12":
            t = S.cloudsen12_table()
            ids, got = set(t[t.split == "test"].id.astype(str)), set(v.sample_id.astype(str))
        else:
            t = S.kurosiwo_table()
            ids, got = set(int(x) for x in t[t.split == "test"].idx), set(int(x) for x in v.sample_id)
        ok_ids = ids == got
        copied = None
        if task in ("pastis", "cloudsen12") and views_override is None:
            cp = {int(k): int(x) for k, x in json.loads((d / "t1_copy.json").read_text())["s2"].items()}
            new = np.load(d / "S2L2A_tok224" / "tokens.npy", mmap_mode="r")
            old = np.load(TT.tok(task, TT.SRC) / "S2L2A_tok224" / "tokens.npy", mmap_mode="r")
            rows = np.array(sorted(cp))
            copied = bool(np.array_equal(np.asarray(new[rows]), np.asarray(old[[cp[r] for r in rows]])))
        out[task] = {"n": int(len(v)), "n_ok": ok_n, "test_only": ok_split, "ids_equal_gb2_test": ok_ids,
                     "copied_rows_equal": copied,
                     "pass": bool(ok_n and ok_split and ok_ids and copied in (None, True))}
    return out


def zt1_control() -> dict:
    v = pd.read_parquet(TT.tok("kurosiwo") / "views.parquet")
    v0 = pd.read_parquet(TT.tok("kurosiwo", TT.SRC) / "views.parquet")
    bad = pd.concat([v, v0[v0.split == "val"].head(1)], ignore_index=True)
    r = zt1({"kurosiwo": bad})["kurosiwo"]
    return {"control": "a val view appended to KuroSiwo's test root", "fails": not r["pass"], "detail": r}


def zt5() -> dict:
    from eo.data import seg_dataset as SD
    spec = lambda: SD.SegSpec("kurosiwo", R.ARM, "dem_s1x3", "test", root=TT.TROOT)        # noqa: E731
    try:
        SD.SegDataset(spec())
        refused = False
    except PermissionError:
        refused = True
    ds = SD.SegDataset(spec(), allow_test=True)
    loads = bool(len(ds.views) == 2000 and set(ds.views.split) == {"test"})
    src = (REPO / "eo/scripts/eval_seg.py").read_text()
    flag = (src.count('add_argument("--allow-test"') == 2 and src.count("allow_test=a.allow_test") == 2)
    return {"refused_without_flag": refused, "control_with_flag_loads_test_only": loads, "eval_seg_flag_wired": flag,
            "pass": bool(refused and loads and flag)}


def val_alphas() -> dict:
    A2 = R.A2
    j42, j43 = (json.loads((A2 / p).read_text()) for p in ("step70j/read.json", "step70j/s43/read.json"))
    j3, g2 = json.loads((A2 / "step70j3/read.json").read_text()), json.loads((A2 / "umt/g2/read.json").read_text())
    pick = lambda d: sorted(set(float(x) for x in d.values()))                                # noqa: E731
    return {"pastis": {"stack": pick(j42["alphas"]["s196_stack"]) + pick(j43["alphas"]["s196_stack"]),
                       "k8_corrected": pick(j42["alphas"]["s196_k8"]) + pick(j43["alphas"]["s196_k8"])},
            "cloudsen12": {"k40_corrected": pick(j3["alphas"]["C196"]["k40"]),
                           "k8_corrected": pick(j3["alphas"]["C196"]["k8"])},
            "kurosiwo": {"k40_corrected": pick(g2["alphas"]["k40"])}}


def zt6(table=None) -> dict:
    table = table or R.ALPHA
    va = val_alphas()
    rows, ok = {}, True
    for task, ms in va.items():
        for m, chosen in ms.items():
            one = len(set(chosen)) == 1
            eq = one and float(table[task][m]) == chosen[0]
            rows[f"{task}.{m}"] = {"val_chose": chosen, "table": table[task][m], "unanimous": one, "equal": eq}
            ok &= eq
    return {"rows": rows, "pass": bool(ok)}


def cmd_cpu(a) -> int:
    rec = {"stage": "cpu", "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    z1 = zt1()
    rec["ZT1"] = {"tasks": z1, "control": zt1_control()}
    rec["ZT1"]["pass"] = bool(all(t["pass"] for t in z1.values()) and rec["ZT1"]["control"]["fails"])
    ce = {t: (json.loads((OUT / "ceiling" / f"{t}.json").read_text()) if (OUT / "ceiling" / f"{t}.json").exists()
              else None) for t in COUNTS}
    rec["ZT3"] = {t: (None if c is None else {"ceiling": c["ceiling"]["mIoU"], "control": c["control_one_sample_off"],
                                              "validity2": c["validity2"], "validity5": c.get("validity5"),
                                              "pass": c["pass"]}) for t, c in ce.items()}
    rec["ZT3"]["pass"] = bool(all(c is not None and c["pass"] for c in ce.values()))
    ck = json.loads((OUT / "check.json").read_text()) if (OUT / "check.json").exists() else {}
    rec["ZT4"] = {"check_json_pass": bool(ck.get("pass")),
                  "controls_fire": bool(ck and all(m["control_labels_one_off"]["fires"] for m in ck["models"].values())),
                  "labels_equal_sets_load": bool(ck and all(v["equal_to_sets_load"] for v in ck["labels"].values()))}
    rec["ZT4"]["pass"] = bool(all(rec["ZT4"].values()))
    rec["ZT5"] = zt5()
    bad = json.loads(json.dumps(R.ALPHA))
    bad["pastis"]["stack"] = 0.25
    rec["ZT6"] = zt6()
    rec["ZT6"]["control"] = {"table": "the stack at 0.25", "fails": not zt6(bad)["pass"]}
    rec["ZT6"]["pass"] = bool(rec["ZT6"]["pass"] and rec["ZT6"]["control"]["fails"])
    rec["pass"] = bool(all(rec[z]["pass"] for z in ("ZT1", "ZT3", "ZT4", "ZT5", "ZT6")))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate_cpu.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    for z in ("ZT1", "ZT3", "ZT4", "ZT5", "ZT6"):
        print(f"{z}: {'PASS' if rec[z]['pass'] else 'FAIL'}", flush=True)
    print(f"gate cpu {'PASS' if rec['pass'] else 'FAIL'} -> {OUT / 'gate_cpu.json'}", flush=True)
    return 0 if rec["pass"] else 1


def cmd_gpu(a) -> int:
    import torch
    import step70e_tta_tokens as TTA
    import tokenize_kurosiwo as TK
    from eo.geobench import kurosiwo as K
    from eo.terramesh_tok import contract as C, tokenizers as T
    g = torch.cuda.get_device_name(0)
    if a.expect_gpu and a.expect_gpu not in g:
        raise SystemExit(f"expected {a.expect_gpu}, CUDA returned {g}")
    rec = {"stage": "gpu", "gpu": g, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    p = TTA.check("s2", 64, dst=TT.tok("pastis"))
    rec["ZT2_pastis"] = dict(p, pass_=bool(p["equal"] and not p["control_k0_equal"]))
    views = pd.read_parquet(TT.tok("kurosiwo") / "views.parquet")
    inputs = pd.read_parquet(TT.tok("kurosiwo") / "inputs.parquet")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ks = {}
    for mod in ("DEM", "S1GRD"):
        tk = T.build(mod, "cuda")
        sel = inputs[(inputs.modality == mod) & (inputs.view < 32)]
        sel = sel.assign(_s=sel.view.map(views.set_index("view").sample_idx)).sort_values(["_s", "row"])
        stored = np.load(TT.tok("kurosiwo") / C.tok_dir_name(mod) / "tokens.npy", mmap_mode="r")[sel.row.values]
        x, _ = TT.ks_rasters(sel, views)
        again = TK.encode_fixed(tk, K.encoder_input(x, mod)[0].to("cuda"))
        off = sel.assign(view=(sel.view + 1) % len(views))
        xo, _ = TT.ks_rasters(off, views)
        ctl = TK.encode_fixed(tk, K.encoder_input(xo, mod)[0].to("cuda"))
        ks[mod] = {"rows": int(len(sel)), "equal": bool(np.array_equal(np.asarray(stored), again)),
                   "control_one_off_equal": bool(np.array_equal(np.asarray(stored), ctl)),
                   "control_token_share_equal": float((np.asarray(stored) == ctl).mean())}
    rec["ZT2_kurosiwo"] = ks
    rec["pass"] = bool(rec["ZT2_pastis"]["pass_"] and all(v["equal"] and not v["control_one_off_equal"]
                                                         for v in ks.values()))
    (OUT / "gate_gpu.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps(rec, default=str), flush=True)
    print(f"gate gpu (ZT2) {'PASS' if rec['pass'] else 'FAIL'} -> {OUT / 'gate_gpu.json'}", flush=True)
    return 0 if rec["pass"] else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cpu", "gpu"])
    ap.add_argument("--expect-gpu", default=None)
    a = ap.parse_args()
    sys.exit(cmd_cpu(a) if a.stage == "cpu" else cmd_gpu(a))


if __name__ == "__main__":
    main()
