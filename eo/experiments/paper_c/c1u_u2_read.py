#!/usr/bin/env python
"""Paper C, Thread 1, C1.U's U2 read (2026-12-13): N6's read (A1's margins) on U's own pair, on Kuma.

U2 (N6-U) is N6's temporal stage on the base trained with LULC in the universal map tokenizer (token set
clean_lulcmap). Its read is N6's rule unchanged (docs plan, C1.U, "U2's read: the rule"), with U's references:
U's extended base read by the nc1 reading `base` (its tag `b10cltrxnct_base`, under U's own out-root, because the
frozen layout file names that tag as the reading its baselines are chosen on), and the forgetting pass paired with
U's extended base.

eval_temporal.py, pilot_compare.py and pilot_margins.py name val_clean in a module constant (VAL). This runs them
unchanged with VAL set to a lulcmap root, so every LULC block holds U's map tokens. It refuses a root without
lulcmap_build.json, so it cannot read val_clean by mistake. Nothing shared is edited.

    temporal <eval_temporal.py args>   eval_temporal.py (run / report), VAL = --val-root
    forgetting <eval_forgetting.py args>   eval_forgetting.py (its rows come from --arm-config's token set)
    pilot_compare <args>                pilot_compare.py, VAL = --val-root
    margins <args>                      pilot_margins.py, VAL = --val-root
    g1run --clean ROOT <eval_temporal.py run args>   G1's reading: eval_temporal.py with VAL = a val_clean root
                                        (refused if it is a lulcmap root), for N6 final's stored unit
    gate1 --stored DIR --new DIR        G1: a stored unit read again (t.bar2__NDVI) within 1e-4 per location;
                                        control: the stored t.bar2__S2L2A differs by more than 0.1
    gate2 --clean ROOT --val-root ROOT  G2 (CPU): t.left_out__S2L2A for 8 Step 0 locations equal outside LULC,
                                        LULC differs and lies in LULC's slot; control: clean against clean
    gate3 --base-run ... --u2-run ...   G3: the readings' records (see its arguments)

--val-root (or C1U_VAL_ROOT) comes before the command. On a GPU, the fp32 passes refuse TF32.

.venv. GPU for `temporal run` and `forgetting`, CPU otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

OVERLAY = "eo_terramesh/arm_b10cltrxncut_vanilla"
U_BASE_SHA = "7fa42212403f43e1bd096fdbccf295a9935270da0239e34bed39efad0ee3d753"
LULC_MOD = 6                                    # eo_vocab's modality id of LULC (v1 and nc alike)


def lulcmap_root(p) -> Path:
    p = Path(p)
    if not (p / "lulcmap_build.json").is_file():
        sys.exit(f"{p} has no lulcmap_build.json: not a lulcmap root")
    return p


def by_path(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def no_tf32():
    import torch
    if torch.cuda.is_available():
        if torch.get_float32_matmul_precision() != "highest" or torch.backends.cuda.matmul.allow_tf32:
            sys.exit(f"TF32 is on (matmul precision {torch.get_float32_matmul_precision()!r}): fp32 refused")


def run_main(mod, prog: str, args) -> int:
    sys.argv = [prog] + list(args)
    r = mod.main()
    return int(r or 0)


# ------------------------------------------------------------------------------------------------- gates
def gate1(a) -> int:
    import numpy as np
    s, n, c = (np.load(a.stored / "t.bar2__NDVI.npz"), np.load(a.new / "t.bar2__NDVI.npz"),
               np.load(a.stored / "t.bar2__S2L2A.npz"))
    same_locs = bool(np.array_equal(s["locations"], n["locations"]) and np.array_equal(s["t"], n["t"]))
    d = float(np.abs(s["ce"] - n["ce"]).max()) if same_locs else float("inf")
    dc = float(np.abs(c["ce"] - n["ce"]).max())
    rep = {"locations_equal": same_locs, "n": int(len(n["ce"])), "max_abs_ce_diff": d,
           "mean_stored": float(s["ce"].mean()), "mean_new": float(n["ce"].mean()),
           "pass": same_locs and d <= 1e-4,
           "control_S2L2A_max_abs_diff": dc, "control_fired": dc > 0.1}
    rep["passed"] = rep["pass"] and rep["control_fired"]
    print(json.dumps(rep, indent=1))
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1) + "\n")
    return 0 if rep["passed"] else 1


def _seqs(root: Path, n: int):
    E = by_path("eval_temporal_g2", "eo/scripts/eval_temporal.py")
    from eo.eval import temporal as ET
    doc = ET.load_layouts("nc1")
    temporal, index = ET.dev_temporal(root, vocab="nc")
    locs, _, _ = ET.step0_locations(index)
    u = next(x for x in E.readings(doc)["base"] if x["key"] == "t.left_out__S2L2A")
    items, _, ex = E.build_items(temporal, doc, u, locs[:n])
    return [ts.full for ts in ex["ts"]], temporal


def _compare(fa, fb, lo, hi):
    import torch
    out = {"equal_outside_lulc": True, "lulc_positions": 0, "lulc_differ": 0, "lulc_in_slot": True,
           "other_equal": True}
    for x, y in zip(fa, fb):
        for k in ("attention_mask", "position_ids", "modality_ids"):
            if not torch.equal(x[k], y[k]):
                out["other_equal"] = False
        lul = x["modality_ids"] == LULC_MOD
        body = lul & (x["input_ids"] >= lo) & (x["input_ids"] < hi) | lul & (y["input_ids"] >= lo) & (y["input_ids"] < hi)
        if not torch.equal(x["input_ids"][~lul], y["input_ids"][~lul]):
            out["equal_outside_lulc"] = False
        out["lulc_positions"] += int(body.sum())
        out["lulc_differ"] += int((x["input_ids"][body] != y["input_ids"][body]).sum())
        yb = y["input_ids"][body]
        if not bool(((yb >= lo) & (yb < hi)).all()):
            out["lulc_in_slot"] = False
    return out


def gate2(a) -> int:
    from eo.data import eo_vocab_nc as VN
    m = VN.get_modality("LULC")
    lo, hi = int(m.codebook_offset), int(m.codebook_offset + m.codebook_size)
    fc, _ = _seqs(a.clean, a.n)
    fu, _ = _seqs(a.val_root, a.n)
    test = _compare(fc, fu, lo, hi)
    ctl = _compare(fc, _seqs(a.clean, a.n)[0], lo, hi)
    rep = {"clean": str(a.clean), "lulcmap": str(a.val_root), "n": a.n, "lulc_slot": [lo, hi], "test": test,
           "control_clean_vs_clean": ctl}
    rep["pass"] = (test["other_equal"] and test["equal_outside_lulc"] and test["lulc_positions"] > 0
                   and test["lulc_differ"] > 0 and test["lulc_in_slot"])
    rep["control_fired"] = ctl["lulc_differ"] == 0          # the same check finds no LULC difference on clean
    rep["passed"] = rep["pass"] and rep["control_fired"]
    print(json.dumps(rep, indent=1))
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1) + "\n")
    return 0 if rep["passed"] else 1


def _run_problems(run: dict, root_name: str, base: bool, u2_sha: str = None):
    p = []
    if Path(run.get("root", "")).name != root_name:
        p.append(f"root {run.get('root')}")
    if run.get("temporal_config") != OVERLAY:
        p.append(f"temporal_config {run.get('temporal_config')}")
    if run.get("precision") != "fp32":
        p.append(f"precision {run.get('precision')}")
    if "L40S" not in str(run.get("gpu")):
        p.append(f"gpu {run.get('gpu')}")
    if run.get("layouts") != "nc1":
        p.append(f"layouts {run.get('layouts')}")
    loaded = run.get("loaded") or {}
    if base:
        if run.get("checkpoint") is not None or loaded.get("conversion_weights_sha256") != U_BASE_SHA:
            p.append(f"base weights {loaded.get('conversion_weights_sha256')}")
    else:
        if Path(str(run.get("checkpoint"))).name != "checkpoint-23680" or "c1u_u2_" not in str(run.get("checkpoint")):
            p.append(f"checkpoint {run.get('checkpoint')}")
    return p


def gate3(a) -> int:
    root_name = a.val_root.name
    rep = {}
    rep["base_run"] = _run_problems(json.loads(a.base_run.read_text()), root_name, True)
    rep["u2_run"] = _run_problems(json.loads(a.u2_run.read_text()), root_name, False)
    h = hashlib.sha256((a.u2_kuma_ckpt / "model.safetensors").read_bytes()).hexdigest()
    rep["u2_weights"] = [] if h == a.u2_sha else [f"copied checkpoint {h[:12]} != {a.u2_sha[:12]}"]
    fb, fu = (json.loads((d / "forgetting.json").read_text()) for d in (a.forget_base, a.forget_u2))
    fp = []
    for k in ("arm_config", "token_set", "precision", "n_rows", "vocab", "temporal_config"):
        if fb.get(k) != fu.get(k):
            fp.append(f"{k}: {fb.get(k)} vs {fu.get(k)}")
    if fb.get("token_set") != "clean_lulcmap" or fb.get("precision") != "fp32" or fb.get("n_rows") != 4416:
        fp.append(f"base reading {fb.get('token_set')}, {fb.get('precision')}, {fb.get('n_rows')}")
    if (fb.get("loaded") or {}).get("conversion_weights_sha256") != U_BASE_SHA or fb.get("checkpoint") is not None:
        fp.append("forgetting base is not U's extended base")
    if "L40S" not in str(fb.get("gpu")) or "L40S" not in str(fu.get("gpu")):
        fp.append(f"gpu {fb.get('gpu')} / {fu.get('gpu')}")
    rep["forgetting"] = fp
    ctl = _run_problems(json.loads(a.control_run.read_text()), root_name, True)
    rep["control_n6_base_problems"] = ctl
    rep["pass"] = not any(rep[k] for k in ("base_run", "u2_run", "u2_weights", "forgetting"))
    rep["control_fired"] = bool(ctl)
    rep["passed"] = rep["pass"] and rep["control_fired"]
    print(json.dumps(rep, indent=1))
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1) + "\n")
    return 0 if rep["passed"] else 1


# ------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-root", type=Path, default=os.environ.get("C1U_VAL_ROOT"))
    ap.add_argument("cmd", choices=("temporal", "forgetting", "pilot_compare", "margins", "g1run", "gate1", "gate2",
                                    "gate3"))
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.cmd == "forgetting":
        no_tf32()
        F = by_path("eval_forgetting", "eo/scripts/eval_forgetting.py")
        return run_main(F, "eval_forgetting.py", a.rest)
    if a.cmd == "g1run":
        no_tf32()
        if len(a.rest) < 2 or a.rest[0] != "--clean":
            sys.exit("g1run --clean ROOT <eval_temporal.py run args>")
        clean = Path(a.rest[1])
        if clean.name != "val_clean" or (clean / "lulcmap_build.json").exists():
            sys.exit(f"{clean}: G1 reads N6 final on val_clean")
        E = by_path("eval_temporal", "eo/scripts/eval_temporal.py")
        E.VAL = clean
        return run_main(E, "eval_temporal.py", a.rest[2:])
    if a.cmd == "gate1":
        gp = argparse.ArgumentParser(prog="c1u_u2_read.py gate1")
        gp.add_argument("--out", type=Path, default=None)
        gp.add_argument("--stored", type=Path, required=True)
        gp.add_argument("--new", type=Path, required=True)
        return gate1(gp.parse_args(a.rest))
    if a.val_root is None:
        sys.exit("--val-root (or C1U_VAL_ROOT): the lulcmap root")
    root = lulcmap_root(a.val_root)
    if a.cmd == "temporal":
        no_tf32()
        E = by_path("eval_temporal", "eo/scripts/eval_temporal.py")
        E.VAL = root
        return run_main(E, "eval_temporal.py", a.rest)
    if a.cmd == "pilot_compare":
        M = by_path("pilot_compare", "eo/experiments/temporal/pilot_compare.py")
        M.VAL = root
        return run_main(M, "pilot_compare.py", a.rest)
    if a.cmd == "margins":
        M = by_path("pilot_margins", "eo/experiments/temporal/pilot_margins.py")
        M.VAL = root
        return run_main(M, "pilot_margins.py", a.rest)
    gp = argparse.ArgumentParser(prog=f"c1u_u2_read.py {a.cmd}")
    gp.add_argument("--out", type=Path, default=None)
    if a.cmd == "gate2":
        gp.add_argument("--clean", type=Path, required=True)
        gp.add_argument("--n", type=int, default=8)
        g = gp.parse_args(a.rest)
        g.val_root = root
        return gate2(g)
    for k in ("--base-run", "--u2-run", "--control-run", "--u2-kuma-ckpt", "--forget-base", "--forget-u2"):
        gp.add_argument(k, type=Path, required=True)
    gp.add_argument("--u2-sha", required=True)
    g = gp.parse_args(a.rest)
    g.val_root = root
    return gate3(g)


if __name__ == "__main__":
    sys.exit(main())
