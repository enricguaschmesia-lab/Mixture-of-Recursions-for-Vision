#!/usr/bin/env python
"""Paper C flagship 2, M3's gate on CPU (docs/plans/paper_c_rl.md §5, "M3's implementation" item 8). `.venv`, from M2's
twin of code_rl3. Every check has a control that must fire.

    python eo/scripts/verify_rl_m3.py [--only G1,G3,...] --out /data/enric/reports/paper_c/rl/m3/gate/gate_m3_cpu.json

  G1/G2  the reader reproduces A2's stored read of p7j196 s42 / s43 from A2's stored class maps: the full vote at 0.5
         equals 7.0j('s2) stack (cross-fitted, 0.5 on both halves), the stack's own K8 equals its stored x, and every
         per-patch matrix equals A2's functions' (step70e_read.test2_of) on the same maps. Controls (amended 8 Dec
         00:34): the full vote at alpha 0, 0.25, 0.75 and 1, view k = 1's samples read as view 0, and the 64 maps not
         brought back, each must break the check (the read moves by > 1e-9 and the matrices differ); sizes beside.
  G3     control C's rule on M0's train maps at M0's reference counts equals M0's stored c8 to 1e-9; control: hit and
         fa swapped moves it by > 1 point.
  G4     the counts files hash to M2's records; control: the other seed's file is refused by `read`.
  G5     AP and disagreement on M0's train maps equal M0's stored values to 1e-12; control: the truth rolled by one
         patch moves the rare AP by > 0.05.
  G6     the generator: the local TTA dataset's 3,856 views equal A2's stack record's, patch-major; on CPU at fp32, 2
         views at K = 2, M3's model and generator give the codes eval_seg.py generate's own build gives (s42 start);
         control: seed 1 differs.
  G9     the rule's arithmetic and t_star on synthetic cases, each side of every bar; control: a case failing only
         the condition against C is (M-D) with the note.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rl_m3 as M3                                                  # noqa: E402

A2 = Path("/data/enric/reports/a2_seg")
STACK = {42: "p7jstack_20261128_141935", 43: "p7jstack_20261128_165455"}
A2READ = {42: A2 / "step70j" / "read.json", 43: A2 / "step70j" / "s43" / "read.json"}
M0 = Path("/data/enric/reports/paper_c/rl/m0")
M2 = Path("/data/enric/reports/paper_c/rl/m2")
BASE = "/data/enric/runs/pretrain/a2_seg/base/b10cltrxnct_ext_map_nc_ckpt2960"
START = {42: "/data/enric/runs/pretrain/a2_seg/p7j196_s42_20261128_141935/checkpoint-925",
         43: "/data/enric/runs/pretrain/a2_seg/p7j196_s43_20261128_165455/checkpoint-851"}


def check(name, ok, detail, control_fired=None):
    r = {"name": name, "pass": bool(ok) and (control_fired is None or bool(control_fired)), "ok": bool(ok),
         "control_fired": control_fired, "detail": detail}
    print(f"{'PASS' if r['pass'] else 'FAIL'} {name}: {json.dumps(detail, default=float)[:600]}", flush=True)
    return r


def g_a2(seed: int) -> dict:
    import step70e_read as RD
    name = STACK[seed]
    maps, vj, meta = RD.load_maps(name)
    n = len(vj["k"]) // 8
    sids = [vj["sample_id"][8 * i] for i in range(n)]
    labels = RD.labels_for(sids)
    t0 = time.time()
    r = M3.read_maps(maps, vj, labels, None)
    mine = {k: M3.miou_of(v) for k, v in r["cms"].items()}
    a2 = json.loads(A2READ[seed].read_text())
    stored_stack = a2["pairs"]["stack"]["i_s196_minus_b1"]["x"]
    stored_k8 = a2["stack_k8_vs_s196_k8"]["x"]
    prior = json.loads(RD.PRIOR.read_text())
    fn, ids = RD.tta_stacks(maps, vj, "tta64")
    t64 = RD.test2_of(None, prior, stacks=(fn, ids))
    fk8, _ = RD.tta_stacks(maps, vj, "k8")
    t8 = RD.test2_of(None, prior, stacks=(fk8, ids))
    eq = {"fv==A2 tta64 alpha 0.5": bool(np.array_equal(r["cms"]["fv"], t64["_cms"][0.5])),
          "fvp==A2 tta64 alpha 0": bool(np.array_equal(r["cms"]["fvp"], t64["_cms"][0.0])),
          "k8==A2 k8 alpha 0": bool(np.array_equal(r["cms"]["k8"], t8["_cms"][0.0])),
          "k8c==A2 k8 alpha 0.25": bool(np.array_equal(r["cms"]["k8c"], t8["_cms"][0.25])),
          "fv==A2 cross-fit": bool(np.array_equal(r["cms"]["fv"], t64["_cf"]))}
    ok = (abs(mine["fv"] - stored_stack) <= 1e-9 and abs(mine["k8"] - stored_k8) <= 1e-9 and all(eq.values())
          and t64["chosen"] == {"0": 0.5, "1": 0.5})
    # controls (as amended 2026-12-08 00:34): each wrong setting must break the check: the read moves by > 1e-9 AND the
    # per-patch matrices differ; each one's size is reported beside
    from step4_score import per_patch_cm
    p_view1 = np.stack([M3.vote_counts(M3.class_counts(np.asarray(maps[8 * i + 1]), 20)) for i in range(n)])
    cm_view1 = per_patch_cm(p_view1.astype(np.uint8), labels, 20, 19)
    w05 = M3.class_weights(0.5)
    p_nb = np.stack([M3.vote_counts(M3.class_counts(np.concatenate([np.asarray(maps[8 * i + k]) for k in range(8)]), 20),
                                    w05) for i in range(n)])
    cm_nb = per_patch_cm(p_nb.astype(np.uint8), labels, 20, 19)
    wrong = {f"fv at alpha {al}": (t64["_cms"][al], "fv") for al in (0.0, 0.25, 0.75, 1.0)}
    wrong["k8 from view k=1 (not brought back)"] = (cm_view1, "k8")
    wrong["fv without to_k0"] = (cm_nb, "fv")
    ctl, broke = {}, {}
    for nm, (cm, rd) in wrong.items():
        ctl[nm] = M3.miou_of(cm) - mine[rd]
        broke[nm] = abs(ctl[nm]) > 1e-9 and not np.array_equal(cm, r["cms"][rd])
    fired = all(broke.values())
    return check(f"G{1 if seed == 42 else 2} reader reproduces A2's stored read, s{seed}", ok,
                 {"mine": mine, "stored_stack": stored_stack, "stored_k8": stored_k8, "equal": eq,
                  "a2_chosen": t64["chosen"], "controls_delta": ctl, "controls_broke_check": broke, "seconds": time.time() - t0,
                  "ap": r["ap"], "disagreement": r["disagreement"]}, fired)


def m0_train():
    sys.path.insert(0, str(M3.REPO / "eo" / "experiments" / "paper_c"))   # rl_signal, which M0's script imports
    sys.path.insert(0, str(M0 / "code"))                                    # M0's frozen copy of rl_map_signal.py
    import rl_map_signal as R0
    d = json.loads((M0 / "draw.json").read_text())
    maps = np.load(M0 / "train_dec" / "classmaps.npy", mmap_mode="r")
    truth = R0.train_truth(d["sample_id_gen"])
    if maps.shape[0] != len(truth):
        raise RuntimeError(f"M0's maps {maps.shape} for {len(truth)} labels")
    return R0, maps, truth


def vcounts_of(R0, maps, truth):
    S = R0.S
    v = np.zeros((len(maps), 20, 3), np.int64)
    for i in range(len(maps)):
        mv = np.asarray(maps[i])
        v[i] = S.counts_of(S.seg_cm(S.vote(mv, 20)[None], truth[i].astype(np.int64), 20, 19))[0]
    return v


def g3_g5() -> list:
    R0, maps, truth = m0_train()
    stored = json.loads((M0 / "read.json").read_text())["beside_train_only"]
    vc = vcounts_of(R0, maps, truth)
    vj = {"view": list(range(len(maps))), "sample_id": [str(i) for i in range(len(maps))], "k": [0] * len(maps)}
    r = M3.read_maps(maps, vj, truth, vc, k0_only=True)
    c8 = M3.miou_of(r["cms"]["c8"])
    S = R0.S
    c8_m0 = S.miou(S.counts_of(r["cms"]["c8"]), 19)[0]
    out = []
    # G3 control: hit and fa swapped
    hit, fa, ok = M3.c_weights(vc, 19)
    from step4_score import per_patch_cm
    p_sw = np.stack([M3.c_rule(M3.class_counts(np.asarray(maps[i]), 20), 8, fa, hit, ok) for i in range(len(maps))])
    c8_sw = M3.miou_of(per_patch_cm(p_sw.astype(np.uint8), truth, 20, 19))
    out.append(check("G3 control C's rule reproduces M0's c8", abs(c8 - stored["C"]["macro"]) <= 1e-9
                     and abs(c8_m0 - stored["C"]["macro"]) <= 1e-9,
                     {"mine_a2_miou": c8, "mine_m0_miou": c8_m0, "stored": stored["C"]["macro"],
                      "control_swapped": c8_sw}, abs(c8_sw - c8) > 1.0))
    ap = r["ap"]["8"]
    dis = r["disagreement"]
    okk = (abs(ap["rarest7_m0"] - stored["AP"]["rarest7"]) <= 1e-12 and abs(ap["rest"] - stored["AP"]["rest"]) <= 1e-12
           and abs(dis["k8_nonvoid"] - stored["disagreement_share"]) <= 1e-12
           and abs(dis["k8_all"] - stored["disagreement_share_all_pixels"]) <= 1e-12)
    rolled = np.roll(truth, 1, axis=0)
    rr = M3.read_maps(maps, vj, rolled, None, k0_only=True)
    out.append(check("G5 AP and disagreement reproduce M0's", okk,
                     {"ap_rare": ap["rarest7_m0"], "stored_rare": stored["AP"]["rarest7"], "ap_rest": ap["rest"],
                      "stored_rest": stored["AP"]["rest"], "dis": dis, "control_rolled_ap_rare": rr["ap"]["8"]["rarest7_m0"]},
                     abs(rr["ap"]["8"]["rarest7_m0"] - ap["rarest7_m0"]) > 0.05))
    return out


def g4() -> dict:
    j = {s: json.loads((M2 / f"counts_s{s}.json").read_text()) for s in (42, 43)}
    h = {s: M3.sha256_file(M2 / f"counts_s{s}.npz") for s in (42, 43)}
    ok = all(h[s] == j[s]["npz_sha256"] for s in (42, 43))
    refused = False                         # control: `read`'s own check, given seed 43's file under seed 42's hash
    try:
        M3.counts_entries(str(M2 / "counts_s43.npz"), j[42]["npz_sha256"])
    except SystemExit:
        refused = True
    return check("G4 the counts files hash to M2's records", ok,
                 {"sha": h, "records": {s: j[s]["npz_sha256"] for s in (42, 43)},
                  "start_of_record": {s: j[s]["start"] for s in (42, 43)}}, refused)


def g6() -> dict:
    import torch
    from eo.data import seg_dataset as SD
    from eo.eval import seg as SEG
    from eo.finetune.init import build_finetuned
    torch.set_float32_matmul_precision("highest")
    rec = json.loads((A2 / "step70e" / "gen" / STACK[42] / "full_k8" / "record.json").read_text())
    env = M3._setup(START[42], BASE, M3.TTA_ROOT, M3.CONFIG)
    ds = M3.val_dataset(env["cfg"], M3.TTA_ROOT)
    views_ok = (list(ds.views.view.values) == rec["views"]
                and (ds.views.k.values.reshape(-1, 8) == np.arange(8)).all())
    vs = np.asarray(ds.views.view.values[:2], np.int64)
    t0 = time.time()
    mine = SEG.generate_views(env["model"], ds, vs, "full", 2, False, 1.0, 0, 2, "cpu")["codes"]
    model, cfg = build_finetuned("eo_seg/s70j_b4375", START[42], device="cpu",
                                 overrides=[f"seg.root={M3.TTA_ROOT}", f"finetune.init_from={BASE}"])
    model.float()
    spec = SD.spec_from_cfg(cfg, "eval")
    spec.variant = "full"
    ds2 = SD.SegDataset(spec, max_length=None, seed=int(cfg.get("seed", 42)))
    theirs = SEG.generate_views(model, ds2, vs, "full", 2, False, 1.0, 0, 2, "cpu")["codes"]
    ctl = SEG.generate_views(model, ds2, vs, "full", 2, False, 1.0, 1, 2, "cpu")["codes"]
    return check("G6 the generator equals eval_seg's build", views_ok and np.array_equal(mine, theirs),
                 {"views_equal_a2_stack_record": views_ok, "codes_equal": bool(np.array_equal(mine, theirs)),
                  "control_seed1_agree": float((ctl == theirs).mean()), "seconds": time.time() - t0},
                 not np.array_equal(ctl, theirs))


def g9() -> dict:
    base = {"rl": {"fv": 40.0, "k8": 34.0}, "a": {"fv": 39.0, "k8": 32.0},
            "start": {"fv": 39.2, "k8": 31.5, "c8": 33.0, "cfv": 39.0}}

    def pt(**kw):
        out = {}
        for s in (42, 43):
            m = json.loads(json.dumps(base))
            for k, v in kw.items():
                who, rd = k.split("_")
                m[who][rd] = v
            out[s] = m
        return out
    cases = [
        ("M-C", pt()),                                       # k8 +2.5 over start, +2 over A, +1 over C; fv +0.8 only
        ("M-A", pt(rl_fv=40.3, a_fv=39.7, start_cfv=39.7)),  # +1.1, +0.6, +0.6
        ("M-D", pt(start_cfv=39.9, rl_fv=40.3, a_fv=39.7, start_c8=33.6)),  # fails C at the claim's reads
        ("M-B", pt(rl_k8=38.8, a_k8=38.2, start_c8=38.2, rl_fv=39.9)),        # k8 ≥ fv(start) − 0.5 (−0.4)
        ("M-D", pt(rl_k8=33.4)),                              # +1.9 over start: under 2.0
        ("M-D", pt(a_k8=33.6)),                               # +0.4 over A
    ]
    got = [M3.rule(p)["row"] for _, p in cases]
    ok = got == [c[0] for c in cases]
    only_c = M3.rule(pt(start_c8=33.6))                      # (M-C) but for C
    one_seed = pt(rl_k8=34.0)
    one_seed[43]["rl"]["k8"] = 33.0                           # seed 43 fails (M-C)
    ts = [M3.t_star({1.0: 0.70, 0.95: 0.68, 0.9: 0.66, 0.85: 0.64, 0.8: 0.62}, 0.6458811),
          M3.t_star({1.0: 0.60, 0.95: 0.58}, 0.6458811), M3.t_star({1.0: 0.7, 0.6: 0.68}, 0.6458811)]
    ts_ok = ts[0]["T"] == 0.86 and ts[0]["matched"] and ts[1]["T"] == 1.0 and not ts[1]["matched"] \
        and ts[2]["T"] == 0.6 and not ts[2]["matched"]
    fired = only_c["row"] == "M-D" and only_c["note"] is not None and M3.rule(one_seed)["row"] == "M-D"
    return check("G9 the rule's arithmetic and t_star", ok and ts_ok,
                 {"expected": [c[0] for c in cases], "got": got, "t_star": ts, "only_c": only_c["note"]}, fired)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="G9,G4,G3,G1,G2,G6")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    want = a.only.split(",")
    res = []
    for g in want:
        try:
            if g == "G1":
                res.append(g_a2(42))
            elif g == "G2":
                res.append(g_a2(43))
            elif g == "G3":
                res += g3_g5()
            elif g == "G4":
                res.append(g4())
            elif g == "G6":
                res.append(g6())
            elif g == "G9":
                res.append(g9())
        except Exception as e:                                   # a crash is a FAIL, recorded
            import traceback
            res.append({"name": g, "pass": False, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()})
            print(f"FAIL {g}: {type(e).__name__}: {e}", flush=True)
    doc = {"what": "Paper C flagship 2, M3's CPU gate (eo/scripts/verify_rl_m3.py)", "checks": res,
           "passed": sum(r["pass"] for r in res), "of": len(res), "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "rl_m3_sha256": M3.sha256_file(HERE / "rl_m3.py"), "self_sha256": M3.sha256_file(Path(__file__))}
    M3.write_json(Path(a.out), doc)
    print(f"{doc['passed']} of {doc['of']} -> {a.out}")
    return 0 if doc["passed"] == doc["of"] else 1


if __name__ == "__main__":
    sys.exit(main())
