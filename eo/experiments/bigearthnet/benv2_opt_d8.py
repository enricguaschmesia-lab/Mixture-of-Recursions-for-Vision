#!/usr/bin/env python
"""BEN v2 optimisation O4b: every BEN v2 row's inputs in the 8 dihedral views, tokenized as Step 2 tokenized them
(docs/plans/a4_ben_v2_optimize.md, O4b; `a2seg` env, the GTX Titan X under A1's lock).

    python eo/experiments/bigearthnet/benv2_opt_d8.py tokens --modality S2L2A
    python eo/experiments/bigearthnet/benv2_opt_d8.py tokens --modality S1GRD
    python eo/experiments/bigearthnet/benv2_opt_d8.py check            # writes <root>/check.json

Root /data/enric/data/geobench2_tta/benv2/tok/<MOD>_tok224/: tokens.npy (224,000 x 196, uint16), present.npy, metadata.json.
PATCH-MAJOR: row 8 i + k holds index row i in view k, where view k is eo/geobench/s2.dihedral(x, k) (k mod 4 quarter-turns
counter-clockwise over the pixel axes, then a left-right flip if k >= 4) applied to the packed 120-px arrays before Step 2's
contract (eo/geobench/benv2.py: one bilinear 120 -> 224, v1 stats; S1 reordered to (VV, VH)). The bilinear resampling
(align_corners False) commutes with the 8 views on a square grid, so this equals the view of the contract's input.
View 0's rows are COPIED from Step 2's tokens (/data/enric/data/geobench2/benv2/tok), never re-encoded; `check` re-encodes a
sample of every view to confirm the stored tokens. Encoding as Step 2: batch 32, the tail padded by repeating the chunk's
first row, TF32 off after terratorch's import, one card. Test rows' inputs are tokenized; no label is read here.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))
from eo.geobench import benv2 as B  # noqa: E402
from eo.geobench.s2 import dihedral  # noqa: E402

D8_ROOT = Path("/data/enric/data/geobench2_tta/benv2/tok")
VIEWS = 8
N = sum(B.COUNTS.values())
CHUNK = 256


def _commit() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def view_input(mod: str, rows: np.ndarray, k: int) -> torch.Tensor:
    """The contract's encoder input for packed rows `rows` (sorted) in view k."""
    if mod == "S2L2A":
        x = np.load(B.PACKED / "S2.npy", mmap_mode="r")[rows]
        return B.s2_input(dihedral(np.asarray(x), k))
    x = np.load(B.PACKED / "S1_vhvv.npy", mmap_mode="r")[rows]
    return B.s1_input(dihedral(np.asarray(x), k))[0]


def _gpu(expect: str):
    gpu = torch.cuda.get_device_name(0)
    if expect and expect not in gpu:
        raise SystemExit(f"expected {expect}, CUDA returned {gpu}")
    return gpu


def cmd_tokens(a) -> None:
    from eo.terramesh_tok import contract as C, tokenizers as T
    from tokenize_benv2 import encode_fixed
    gpu = _gpu(a.expect_gpu)
    mod = a.modality
    tok = T.build(mod, "cuda")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    src = B.TOK_ROOT / C.tok_dir_name(mod)
    smeta = json.loads((src / "metadata.json").read_text())
    if not smeta.get("complete") or smeta.get("gpu") != gpu:
        raise SystemExit(f"{src}: complete {smeta.get('complete')}, written on {smeta.get('gpu')}, here {gpu}")
    out = D8_ROOT / C.tok_dir_name(mod)
    out.mkdir(parents=True, exist_ok=True)
    tpath, ppath = out / "tokens.npy", out / "present.npy"
    tokens = (np.load(tpath, mmap_mode="r+") if tpath.exists()
              else np.lib.format.open_memmap(tpath, mode="w+", dtype=np.uint16, shape=(N * VIEWS, C.TOKENS_PER_SAMPLE)))
    present = np.load(ppath) if ppath.exists() else np.zeros(N * VIEWS, bool)
    # view 0: Step 2's tokens, copied
    base = np.load(src / "tokens.npy")
    if not present[0::VIEWS].all():
        tokens[0::VIEWS] = base
        present[0::VIEWS] = True
        tokens.flush()
    t0, done = time.time(), 0
    for k in range(1, VIEWS):
        todo = np.flatnonzero(~present[k::VIEWS])
        if a.limit:
            todo = todo[: a.limit]
        print(f"benv2 d8 {mod} view {k}: {len(todo)} rows to go, on {gpu}", flush=True)
        for c0 in range(0, len(todo), CHUNK):
            rows = todo[c0:c0 + CHUNK]
            x = view_input(mod, rows, k)
            t = encode_fixed(tok, x)
            del x
            assert t.shape == (len(rows), C.TOKENS_PER_SAMPLE) and t.min() >= 0 and t.max() < C.CODEBOOK[mod]
            tokens[VIEWS * rows + k] = t.astype(np.uint16)
            tokens.flush()
            present[VIEWS * rows + k] = True
            with open(str(ppath) + ".tmp", "wb") as fh:
                np.save(fh, present)
            os.replace(str(ppath) + ".tmp", ppath)
            done += len(rows)
            if (c0 // CHUNK) % 10 == 0:
                print(f"  view {k}: {c0 + len(rows)}/{len(todo)}  {done / (time.time() - t0):.1f} rows/s", flush=True)
    with open(str(ppath) + ".tmp", "wb") as fh:
        np.save(fh, present)
    os.replace(str(ppath) + ".tmp", ppath)
    meta = {"task": "benv2 dihedral views (A4 optimisation O4b)", "modality": mod, "n_rows": N * VIEWS, "views": VIEWS,
            "layout": "patch-major: row 8 i + k = index row i in view k (eo/geobench/s2.dihedral(x, k) on the packed arrays)",
            "n_present": int(present.sum()), "complete": bool(present.all()), "view0": f"copied from {src}",
            "tokenizer": C.TOKENIZER[mod], "crop": C.CROP, "tokens_per_sample": C.TOKENS_PER_SAMPLE, "batch": 32,
            "tail_padding": "first row repeated", "tf32": False, "gpu": gpu, "fork_commit": _commit(),
            "packed_sha256": json.loads((B.PACKED / "metadata.json").read_text())["sha256"],
            "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(str(out / "metadata.json") + ".tmp", "w") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(str(out / "metadata.json") + ".tmp", out / "metadata.json")
    print(json.dumps({k: meta[k] for k in ("n_present", "complete")}), flush=True)


def cmd_check(a) -> None:
    """Each check with a control that fails it: view 0 = Step 2's tokens (control: view 1 in its place); 64 rows per view
    re-encoded equal the stored ones (control: compared with the next view's stored rows); every view differs from view 0."""
    from eo.terramesh_tok import contract as C, tokenizers as T
    from tokenize_benv2 import encode_fixed
    gpu = _gpu(a.expect_gpu)
    torch.set_float32_matmul_precision("highest")
    res = {}
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(N, 64, replace=False))
    for mod in ("S2L2A", "S1GRD"):
        tok = T.build(mod, "cuda")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        d = D8_ROOT / C.tok_dir_name(mod)
        st = np.load(d / "tokens.npy", mmap_mode="r")
        pres = np.load(d / "present.npy")
        base = np.load(B.TOK_ROOT / C.tok_dir_name(mod) / "tokens.npy")
        r = {"complete": bool(pres.all()),
             "view0_equal_step2": bool(np.array_equal(np.asarray(st[0::VIEWS]), base)),
             "control_view1_equal_step2": bool(np.array_equal(np.asarray(st[1::VIEWS]), base))}
        eq, ctl, agree0 = [], [], []
        for k in range(VIEWS):
            t = encode_fixed(tok, view_input(mod, rows, k))
            eq.append(bool(np.array_equal(t, np.asarray(st[VIEWS * rows + k]))))
            ctl.append(bool(np.array_equal(t, np.asarray(st[VIEWS * rows + (k + 1) % VIEWS]))))
            agree0.append(float((np.asarray(st[VIEWS * rows + k]) == np.asarray(st[VIEWS * rows])).mean()))
        r.update(reencoded_equal=eq, control_next_view_equal=ctl, token_agreement_with_view0=agree0)
        r["pass"] = (r["complete"] and r["view0_equal_step2"] and not r["control_view1_equal_step2"] and all(eq)
                     and not any(ctl) and max(agree0[1:]) < 0.5)
        res[mod] = r
        print(mod, json.dumps(r), flush=True)
    res.update(rows=rows.tolist(), gpu=gpu, at=time.strftime("%Y-%m-%d %H:%M:%S"),
               all_pass=all(res[m]["pass"] for m in ("S2L2A", "S1GRD")))
    (D8_ROOT / "check.json").write_text(json.dumps(res, indent=1) + "\n")
    print("all pass" if res["all_pass"] else "FAIL", flush=True)
    sys.exit(0 if res["all_pass"] else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tokens")
    p.add_argument("--modality", required=True, choices=("S2L2A", "S1GRD"))
    p.add_argument("--expect-gpu", default="GTX TITAN X")
    p.add_argument("--limit", type=int, default=0)
    q = sub.add_parser("check")
    q.add_argument("--expect-gpu", default="GTX TITAN X")
    a = ap.parse_args()
    {"tokens": cmd_tokens, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
