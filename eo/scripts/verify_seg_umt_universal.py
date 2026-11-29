#!/usr/bin/env python
"""A2 universal map tokenizer, gate ZR (docs/plans/a2_universal_map_tokenizer.md, "R", pre-registered 2026-11-29): the
re-freeze of b224_4375_long under band `universal`, each check with a deliberately broken control that must fail it.
`a2seg`.

  ZR1  the universal record's weights are byte-identical to the diag record's (diag_B_b224_4375_long, arm b4375_224),
       the weights every 196 x 4,375 result read: re-hashed on disk and listed alike in both SHA256SUMS.
       Control: lo12's weights (heldout_B_b224_4375_lo12) differ.
  ZR2  the two records agree in tokens, codes, grid, FSQ levels, input size, rule, palette hash and ceilings; the new
       record carries band universal, passes false, the LULC bar exception and the decision, and frozen.ALL still names
       the diag record for b4375_224. Control: lo12's record differs in its CloudSen12 ceiling.
  ZR3  frozen.verify("universal") re-hashes every file. Control: a flipped weight byte in a writable copy is refused.
  ZR4  (GPU, the GTX Titan X) (a) the universal and b4375_224 loads encode the same 64 val maps per task (PASTIS fold 4
       and CloudSen12 val views as tokenize_maps reads them; LULC and KuroSiwo val maps) to identical codes; control: lo12
       on the same maps differs. (b) the universal load encodes KuroSiwo's 1,000 val maps to exactly the stored
       MAP_b4375_224 tokens G2 trained on (written on that card); control: the maps one view off differ.

    python eo/scripts/verify_seg_umt_universal.py --out /data/enric/reports/a2_seg/umt/universal/gate.json [--only ZR1,..]
    (ZR4 needs CUDA_VISIBLE_DEVICES set to the GTX Titan X; ZR1-ZR3 run with CUDA_VISIBLE_DEVICES=)
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

U, D, LO = "universal_B_b224_4375_long", "diag_B_b224_4375_long", "heldout_B_b224_4375_lo12"
U_ARM, D_ARM, LO_ARM = "universal", "b4375_224", "b4375l12_224"
OUT = Path("/data/enric/reports/a2_seg/umt/universal")
SEG = Path("/data/enric/data/geobench2")
KEYS = ("tokens", "n_codes", "grid", "fsq_levels", "input_size", "rule", "palette_sha256", "ceilings")
RESULTS: dict = {}


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS[name] = {"pass": bool(ok), "detail": detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def _weights(dirname: str) -> tuple[str, str]:
    """(listed sha, re-hashed sha) of a frozen record's one weight file."""
    from eo.maps import frozen
    d = frozen.FROZEN / dirname
    w = [ln.split() for ln in (d / "SHA256SUMS").read_text().splitlines() if ln.split()[1].startswith("weights/")]
    assert len(w) == 1, (dirname, w)
    return w[0][0], frozen._sha(d / w[0][1])


def zr1() -> None:
    u, d, lo = _weights(U), _weights(D), _weights(LO)
    ok = u[0] == u[1] == d[0] == d[1]
    ctl = lo[1] != u[1]
    record("ZR1", ok and ctl, f"universal {u[1][:12]} (listed {u[0][:12]}) = diag {d[1][:12]} (listed {d[0][:12]}): {ok}; "
                              f"control lo12 {lo[1][:12]} differs: {ctl}")


def zr2() -> None:
    from eo.maps import frozen
    ru, rd, rl = (json.loads((frozen.FROZEN / x / "record.json").read_text()) for x in (U, D, LO))
    diff = [k for k in KEYS if ru[k] != rd[k]]
    tags = (ru["band"] == "universal" and ru["candidate"] == "B:b224_4375_long" and ru["passes"] is False
            and ru["bar_exception"]["passes_per_set"] == {"pastis": True, "cloudsen12": True, "lulc": False}
            and ru["decision"]["by"] == "Enric" and ru["same_weights_as"]["record"] == D
            and frozen.ALL[U_ARM] == U and frozen.ALL[D_ARM] == D)
    ctl = [k for k in KEYS if rl[k] != rd[k]]
    record("ZR2", not diff and tags and "ceilings" in ctl,
           f"keys differing from the diag record: {diff or 'none'}; band {ru['band']}, passes {ru['passes']}, "
           f"per set {ru['bar_exception']['passes_per_set']}, decision by {ru['decision']['by']} {ru['decision']['date']}, "
           f"ALL[{U_ARM}] {frozen.ALL[U_ARM]}, ALL[{D_ARM}] {frozen.ALL[D_ARM]}; control lo12 differs in {ctl}")


def zr3() -> None:
    import shutil
    import tempfile
    from eo.maps import frozen
    sums = frozen.verify(U_ARM)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=OUT))
    try:
        shutil.copytree(frozen.FROZEN / U, tmp / U)
        for p in (tmp / U).rglob("*"):              # the frozen tree is read-only and copytree keeps its modes
            p.chmod(p.stat().st_mode | 0o200)
        w = [k for k in sums if k.startswith("weights/")][0]
        with open(tmp / U / w, "r+b") as fh:
            fh.seek(1000)
            b = fh.read(1)
            fh.seek(1000)
            fh.write(bytes([b[0] ^ 1]))
        old = frozen.FROZEN
        frozen.FROZEN = tmp
        try:
            frozen.verify(U_ARM)
            refused = False
        except RuntimeError:
            refused = True
        finally:
            frozen.FROZEN = old
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    record("ZR3", len(sums) == 13 and refused, f"{len(sums)} files re-hashed; control, a flipped weight byte refused: {refused}")


def _maps(task: str, n: int) -> np.ndarray:
    import pandas as pd
    from eo.maps import sets
    sys.path.insert(0, str(REPO / "eo" / "scripts"))
    import tokenize_maps as TM
    if task in ("pastis", "cloudsen12"):
        v = pd.read_parquet(SEG / task / "tok" / "views.parquet")
        return TM.view_labels(task, v[v.split == "val"].iloc[:n])
    lab, _ = sets.load(task, "val")
    return np.asarray(lab[:n])


def zr4() -> None:
    import pandas as pd
    import torch
    from eo.maps import frozen
    sys.path.insert(0, str(REPO / "eo" / "scripts"))
    from tokenize_maps import encode_maps
    gpu = torch.cuda.get_device_name(0)
    if "GTX TITAN X" not in gpu:
        raise SystemExit(f"ZR4 runs on the GTX Titan X; CUDA returned {gpu}")
    tu, td, tl = frozen.load(U_ARM), frozen.load(D_ARM), frozen.load(LO_ARM)
    per, ok_a = {}, True
    for task in ("pastis", "cloudsen12", "lulc", "kurosiwo"):
        lab = _maps(task, 64)
        cu, cd, cl = (encode_maps(t, task, lab) for t in (tu, td, tl))
        eq, ctl = bool(np.array_equal(cu, cd)), float((cu == cl).mean())
        per[task] = {"maps": int(len(lab)), "shape": list(lab.shape[1:]), "equal": eq, "control_lo12_share": round(ctl, 4)}
        ok_a &= eq and ctl < 1.0
    lab, ids = frozen_kurosiwo_val()
    kv = pd.read_parquet(SEG / "kurosiwo" / "tok" / "views.parquet")
    kv = kv[kv.split == "val"].reset_index(drop=True)
    assert kv.sample_id.tolist() == [int(i) for i in ids]
    stored = np.asarray(np.load(SEG / "kurosiwo" / "tok" / "MAP_b4375_224" / "tokens.npy", mmap_mode="r")[kv.view.values])
    cu = np.concatenate([encode_maps(tu, "kurosiwo", np.asarray(lab[s:s + 256])) for s in range(0, len(lab), 256)])
    eq_b = bool(np.array_equal(cu, stored))
    sh = np.concatenate([cu[1:], cu[:1]])           # many KuroSiwo maps are all No Water, so shares stay high: report them
    differ = not np.array_equal(sh, stored)
    tok_share, map_share = float((sh == stored).mean()), float((sh == stored).all(axis=1).mean())
    record("ZR4", ok_a and eq_b and differ,
           f"{gpu}; (a) universal = b4375_224 on 64 val maps per task: {per}; (b) KuroSiwo's {len(cu)} val maps = the "
           f"stored MAP_b4375_224 tokens: {eq_b} (control, one view off: differs {differ}; token share {tok_share:.4f}, "
           f"maps equal {map_share:.4f})")


def frozen_kurosiwo_val():
    from eo.maps import sets
    return sets.load("kurosiwo", "val")


CHECKS = {"ZR1": zr1, "ZR2": zr2, "ZR3": zr3, "ZR4": zr4}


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
