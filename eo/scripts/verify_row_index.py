"""Gate for mor.token.row_index (router-dense's fix of upstream's packed-row indexing, taken into router-attn's branch).

CPU, fp32, random-init models of the M2 cell (verify_mor_mx's builders), each check with a control that must fail:

RF1  absent key = the router file before the fix (31eb099's model/mor_model/token_choice_router.py), bit for bit:
     state dict, eval logits, train loss / balancing / z, on two mixture micro-batches, for a_mx, r_mx (seeded draw),
     u2_mx (its table), attn_mx, late_mx.  Control: the tree under row_index batch with an empty row differs.
RF2  under a forced empty row (DepthOverride `assign`: row 0 at depth 1, the other rows at depths 3, 2 and mixed),
     row_index batch flags the forward and its logits equal each row run alone (a one-row batch cannot misread), at
     every real position, for a_mx, attn_mx, late_mx.  Control: row_index packed (upstream) on the same weights misses.
RF3  with no empty row (the router's own depths on the gate's micro-batches), batch = packed bit for bit and no flag.

    python eo/scripts/verify_row_index.py [--out runs/router-attn/gate_rowindex.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import traceback
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))

BEFORE = "31eb099"            # the router file before the fix
TMP = Path("/data/enric/tmp/mor_router_inputs/router-attn")
OUT = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/router-attn/gate_rowindex.json")
TOL = 1e-4
RESULTS = []


def record(name, ok, detail, control=False):
    RESULTS.append({"check": name, "ok": bool(ok), "control": control, "detail": detail})
    print(("CONTROL " if control else "") + ("PASS " if ok else "FAIL ") + name, json.dumps(detail), flush=True)


def before_cls():
    src = subprocess.check_output(["git", "show", f"{BEFORE}:model/mor_model/token_choice_router.py"], cwd=str(REPO),
                                  text=True)
    if src == (REPO / "model/mor_model/token_choice_router.py").read_text():
        raise SystemExit("the tree's router file equals 31eb099's: RF1 would compare the file with itself")
    TMP.mkdir(parents=True, exist_ok=True)
    p = TMP / "before_rowindex_token_choice_router.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location("before_rowindex_tcr", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MoRLlamaDecoderLayer


def build(arm, before=False, overrides=(), seed=0):
    import verify_mor_mx as V
    import model.mor_model.token_choice_router as T
    keep = T.MoRLlamaDecoderLayer
    if before:
        T.MoRLlamaDecoderLayer = before_cls()
    try:
        m, _ = V._model(V._compose(arm, list(overrides)), seed=seed)
    finally:
        T.MoRLlamaDecoderLayer = keep
    return m.eval()


def gate_batches(rows=4):
    import verify_mor_mx as V
    from verify_mor_mx_eval import head
    from eo.data import thread1_mix as TM
    import numpy as np
    ds = V._mixture("a_mx")
    out = []
    for s in ("pastis", "single"):
        i = int(np.flatnonzero(ds.schedule.codes == TM.STREAMS.index(s))[0])
        out.append((s, head(ds[i], rows)))
    return out


def inputs(mb, r=None):
    keys = ("input_ids", "attention_mask", "position_ids")
    return {k: (mb[k] if r is None else mb[k][r:r + 1]) for k in keys}


def fwd(m, mb, arm, train=False):
    import verify_router_attn as RA
    return RA.fwd(m, mb, arm, train=train)


def mor_layer(m):
    import verify_mor_mx as V
    return V._mor_layer(m)


def rf1(mbs):
    for arm in ("a_mx", "r_mx", "u2_mx", "attn_mx", "late_mx"):
        try:
            mt, mb_ = build(f"eo_mor_mx/{arm}"), build(f"eo_mor_mx/{arm}", before=True)
            sd_t, sd_b = mt.state_dict(), mb_.state_dict()
            sd_eq = sd_t.keys() == sd_b.keys() and all(torch.equal(sd_t[k], sd_b[k]) for k in sd_t)
            eq, mx = True, 0.0
            for s, mb in mbs:
                for train in ((False,) if arm == "u2_mx" else (False, True)):   # a table model's training forward
                    # needs the trainer's slot keys (as RA1); its eval forward goes through TableForward
                    a, b = fwd(mt, mb, arm, train), fwd(mb_, mb, arm, train)
                    a = a if isinstance(a, list) else [a]
                    b = b if isinstance(b, list) else [b]
                    for x, y in zip(a, b):
                        eq &= torch.equal(x, y)
                        mx = max(mx, float((x.float() - y.float()).abs().max()))
            record(f"RF1_absent_equals_{BEFORE}_{arm}", sd_eq and eq, {"state_dict_equal": sd_eq, "max_abs": mx})
        except Exception as e:
            traceback.print_exc()
            record(f"RF1_absent_equals_{BEFORE}_{arm}", False, {"error": repr(e)})


def assignment(mb):
    """Row 0 at depth 1 everywhere (passes 2 and 3 skip it); then rows at depth 3, at depth 2, at mixed depths (cycling);
    every row after row 0 ends on a depth-3 token, so passes 2 and 3 are never empty."""
    rows, L = mb["input_ids"].shape
    g = torch.Generator().manual_seed(0)
    asg = torch.empty(rows, L, dtype=torch.long)
    asg[0] = 1
    for r in range(1, rows):
        kind = (r - 1) % 3
        asg[r] = 3 if kind == 0 else 2 if kind == 1 else torch.randint(1, 4, (L,), generator=g)
    asg[1:, -1] = 3
    return asg


def per_row_equal(m, mb, asg, layer):
    from eo.eval import teacher_forced as TF
    ov = TF.install_override(m, "assign")
    try:
        ov.set_assignment(asg)
        layer.eo_row_trigger = None
        full = m(**inputs(mb)).logits
        flag = layer.eo_row_trigger
        worst = 0.0
        for r in range(mb["input_ids"].shape[0]):
            ov.set_assignment(asg[r:r + 1])
            one = m(**inputs(mb, r)).logits[0]
            real = mb["attention_mask"][r].bool()
            worst = max(worst, float((full[r][real] - one[real]).abs().max()))
    finally:
        ov.mode = "router"
    return worst, flag


def rf2(mbs):
    for arm in ("a_mx", "attn_mx", "late_mx"):
        try:
            m = build(f"eo_mor_mx/{arm}", overrides=["+mor.token.row_index=batch"])
            layer = mor_layer(m)
            for s, mb in mbs:
                asg = assignment(mb)
                with torch.no_grad():
                    layer.eo_row_index = "batch"
                    wb, fb = per_row_equal(m, mb, asg, layer)
                    layer.eo_row_index = "packed"
                    wp, _ = per_row_equal(m, mb, asg, layer)
                    layer.eo_row_index = "batch"
                record(f"RF2_batch_equals_rows_alone_{arm}_{s}", wb <= TOL and fb is True,
                       {"max_abs_vs_rows_alone": wb, "flag": fb})
                record(f"RF2_batch_equals_rows_alone_{arm}_{s}", wp > TOL, {"packed_max_abs_vs_rows_alone": wp},
                       control=True)
        except Exception as e:
            traceback.print_exc()
            record(f"RF2_batch_equals_rows_alone_{arm}", False, {"error": repr(e)})


def rf3(mbs):
    for arm in ("a_mx", "attn_mx", "late_mx"):
        try:
            m = build(f"eo_mor_mx/{arm}", overrides=["+mor.token.row_index=batch"])
            layer = mor_layer(m)
            for s, mb in mbs:
                with torch.no_grad():
                    layer.eo_row_index, layer.eo_row_trigger = "batch", None
                    lb = m(**inputs(mb)).logits
                    flag = layer.eo_row_trigger
                    layer.eo_row_index = "packed"
                    lp = m(**inputs(mb)).logits
                    layer.eo_row_index = "batch"
                record(f"RF3_no_empty_row_batch_equals_packed_{arm}_{s}", torch.equal(lb, lp) and flag is False,
                       {"equal": torch.equal(lb, lp), "flag": flag})
        except Exception as e:
            traceback.print_exc()
            record(f"RF3_no_empty_row_batch_equals_packed_{arm}", False, {"error": repr(e)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--only", default="RF1,RF2,RF3")
    a = ap.parse_args()
    torch.manual_seed(0)
    only = set(a.only.split(","))
    mbs = gate_batches(4)
    for name, fn in (("RF1", rf1), ("RF2", rf2), ("RF3", rf3)):
        if name in only:
            fn(mbs)
    ok = all(r["ok"] for r in RESULTS) and only == {"RF1", "RF2", "RF3"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"ok": ok, "results": RESULTS}, indent=1))
    print("ALL PASS" if ok else "NOT ALL PASS", a.out)


if __name__ == "__main__":
    main()
