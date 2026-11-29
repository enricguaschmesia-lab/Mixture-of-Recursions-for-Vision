#!/usr/bin/env python
"""A2 universal map tokenizer, U2e's read (docs/plans/a2_universal_map_tokenizer.md, "U2e", the rule pre-registered
2026-11-28 before any of its code or numbers): does a block-local tokenizer keep the ceiling? `a2seg`, one GPU by name.

    python eo/experiments/segmentation/umt_u2e_read.py --run u224_4375_local --expect-gpu "GTX TITAN X"

  input   /data/enric/reports/a2_seg/step1/U/rcp/<run>/ (pull_u.sh): best.pt (chosen on monitor) and read_best.json
          (Step 1's harness read on the three read sets, with its controls, made on RCP by umt_read)
  rule    viable iff PASTIS fold 4 >= 0.85 and CloudSen12 val >= 0.95 (the plan's floors)
  beside  each ceiling minus b224_4375_long's (the same recipe with B's encoder); one code per colour for pure blocks
          (by construction; a check), on PASTIS train_sub; code statistics on the read sets; KuroSiwo's val ceiling (the
          held-out task, U3's code and palette) beside U3's numbers
  freeze  frozen/diag_U_<run> by Step 1's freeze() (band diag, whether or not it passes), plus step1_B_tok.py (which
          umt_tok imports) copied into the record and listed in its SHA256SUMS
Output: /data/enric/reports/a2_seg/umt/u2e/read.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import shutil
import stat
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path("/data/enric/reports/a2_seg/umt/u2e")
U_ROOT = Path("/data/enric/reports/a2_seg/step1/U/rcp")
FLOORS = {"pastis": 0.85, "cloudsen12": 0.95}
REF = "diag_B_b224_4375_long"


def freeze(run: str, j: dict, read_path: Path) -> dict:
    from eo.experiments.segmentation import step1_O_shortlist as O
    from eo.maps.tokenizers import sha256
    dst = O.ROOT / "frozen" / f"diag_U_{run}"
    if dst.exists():
        return json.loads((dst / "record.json").read_text())
    r = O._row(f"U:{run}", "U", j["read"], {"read": str(read_path)}, None, extra={"gpu": j.get("gpu")})
    w = Path(r["tokenizer"]["weights"])
    if not w.exists() and O.RCP_OUT not in str(w):                 # a course run: its pulled, sha-checked copy
        r["tokenizer"]["weights"] = str(U_ROOT / run / w.name)
    rec = O.freeze(r, "diag")
    base = REPO / "eo/experiments/segmentation/step1_B_tok.py"
    tgt = dst / "code/eo/experiments/segmentation/step1_B_tok.py"
    tgt.parent.chmod(tgt.parent.stat().st_mode | stat.S_IWUSR)
    shutil.copy2(base, tgt)
    sums = dst / "SHA256SUMS"
    sums.chmod(sums.stat().st_mode | stat.S_IWUSR)
    sums.write_text(sums.read_text() + f"{sha256(str(tgt))}  {tgt.relative_to(dst)}\n")
    rec["passes"] = bool(r["passes"])
    rec["bar_exception"] = {"rule": "A2 universal map tokenizer plan, U2e (pre-registered 2026-11-28): a diagnostic "
                            "tokenizer frozen whether or not it passes; never A2's pick without a new decision",
                            "plan_floors": FLOORS, "ceilings": rec["ceilings"]}
    p = dst / "record.json"
    p.chmod(p.stat().st_mode | stat.S_IWUSR)
    p.write_text(json.dumps(rec, indent=1))
    for q in (p, sums, tgt, tgt.parent):
        q.chmod(q.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    return rec


def pure_codes(tok, device: str) -> dict:
    """Distinct codes among pure blocks per colour on PASTIS train_sub (the harness's renders and codes)."""
    from eo.experiments.segmentation import step1_B_tok as T
    from eo.maps import harness as H, sets
    codes = H.tokens(tok, "pastis", "train_sub", "universal", "crop224", cache=False, device=device)
    labels, _ = sets.load("pastis", "train_sub")
    h, w = codes.shape[1:]
    per = {}
    lut = T.colour_lut().to(device)
    for s in range(0, len(labels), 64):
        x = H.render_crops(np.ascontiguousarray(labels[s:s + 64]), "pastis", "universal", tok.input_size, "crop224",
                           device)
        ix = T.rgb_to_index(x, lut)
        n, S = ix.shape[0], ix.shape[1] // h
        b = ix.reshape(n, h, S, w, S).permute(0, 1, 3, 2, 4).reshape(n, h, w, S * S)
        pure = (b.min(-1).values == b.max(-1).values).cpu().numpy()
        col = b[..., 0].cpu().numpy()
        c = codes[s:s + n]
        for k in np.unique(col[pure]):
            per.setdefault(int(k), set()).update(np.unique(c[pure & (col == k)]).tolist())
    return {str(k): len(v) for k, v in per.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="u224_4375_local")
    ap.add_argument("--expect-gpu", required=True)
    a = ap.parse_args()
    gpu = torch.cuda.get_device_name(0)
    if a.expect_gpu not in gpu:
        raise SystemExit(f"expected {a.expect_gpu}, CUDA returned {gpu}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from eo.experiments.segmentation import umt_tok
    from eo.maps import frozen
    import umt_u3_kurosiwo as U3
    d = U_ROOT / a.run
    rp = d / "read_best.json"
    j = json.loads(rp.read_text())
    ceil = {k: j["read"][k]["ceiling"]["mIoU"] for k in ("pastis", "cloudsen12", "lulc")}
    ref = frozen.record("b4375_224")["ceilings"]
    viable = all(ceil[k] >= v for k, v in FLOORS.items())
    res = {"rule": "viable iff PASTIS f4 >= 0.85 and CloudSen12 val >= 0.95", "run": a.run, "ceilings": ceil,
           "viable": viable, "reference_b224_4375_long": ref,
           "minus_reference_points": {k: 100 * (ceil[k] - ref[k]) for k in ceil}, "controls": j.get("controls"),
           "selection": j.get("selection"), "codes": {k: j["read"][k].get("codes") for k in ceil}}
    tok = umt_tok.load(str(d / "best.pt"), "cuda")
    pc = pure_codes(tok, "cuda")
    res["pure_codes_per_colour_pastis_train_sub"] = pc
    res["one_code_per_colour"] = all(v == 1 for v in pc.values())
    # KuroSiwo (held out), with U3's code, palette and maps
    val, tr = U3.load_labels("val"), U3.load_labels("train_sub")
    cv = U3.encode(tok, val, "cuda")
    k = U3.miou_of(tok, cv, val, {"rule": "nearest"}, "cuda")
    u3 = json.loads((U3.OUT / "read.json").read_text())["arms"]
    res["kurosiwo"] = {"ceiling": k["mIoU"], "per_class": k["iou_per_class"], "b4375_224": u3["b4375_224"]["ceiling"],
                       "held_out_bar": "U3: >= 0.95 and within 1.0 point of 0.9678 (beside here; U5's bar)"}
    res["frozen"] = freeze(a.run, j, rp).get("candidate")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "read.json").write_text(json.dumps(res, indent=1, default=str))
    L = ["# A2 universal map tokenizer, U2e's read: a block-local encoder at 196 x 4,375", "",
         f"- **viable (PASTIS >= 0.85 and CloudSen12 >= 0.95): {viable}**",
         "| set | u224_4375_local | b224_4375_long | difference (pt) |", "|---|---|---|---|"]
    for s in ceil:
        L.append(f"| {s} | {ceil[s]:.4f} | {ref[s]:.4f} | {100 * (ceil[s] - ref[s]):+.2f} |")
    L.append(f"| KuroSiwo val (held out) | {k['mIoU']:.4f} | {u3['b4375_224']['ceiling']:.4f} | "
             f"{100 * (k['mIoU'] - u3['b4375_224']['ceiling']):+.2f} |")
    L += ["", f"- one code per colour for pure blocks (a check): {res['one_code_per_colour']} {pc}",
          f"- frozen: {res['frozen']}"]
    (OUT / "read.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
