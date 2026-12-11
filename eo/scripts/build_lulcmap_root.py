#!/usr/bin/env python
"""Paper C, C1.U (2026-12-11): build a lulcmap token root, a root equal to its source but for LULC.

A lulcmap root is `<source>_lulcmap` beside its source (val_clean -> val_clean_lulcmap, train_root ->
train_root_lulcmap). Every entry of the source is a relative symlink to the source's own entry, except
LULC_tok224/, a real directory whose tokens.npy and present.npy are relative symlinks into U0's map
artifact (maps/<split>/MAP_b4375_224: LULC rendered in the universal palette and encoded by the universal
map tokenizer, 196 codes of 4,375) and whose metadata.json is written here in the original schema. A run
reads it with `multimodal.token_set: clean_lulcmap` (eo/terramesh_tok/clean.py, train_split.py).

Refused unless (each check is recorded in the gate file):
  artifact   metadata says complete, every row present, arm b4375_224, 196 tokens, 4,375 codes, crop 224 at
             offset 20 of 264, row-major, uint16, and its index's SHA-256 equals the source's tok_index.parquet
  tokens     shape (rows of the source's index, 196), uint16, every row present, every code < 4,375
  links      every source entry but LULC_tok224 is the same file through the new root (os.path.samefile)
  LULC       the new tokens are the artifact's file; the source's LULC is a different tokenizer, so the
             share of equal codes between the two is recorded (it is no check of anything)
The gate file (clean.LULCMAP_GATE_FILE) is written last, with "pass": true. Nothing is overwritten: an
existing output is refused.

    python eo/scripts/build_lulcmap_root.py --split val   --source <TM>/val_clean  --artifact <TM>/maps/val/MAP_b4375_224
    python eo/scripts/build_lulcmap_root.py --split train --source <TM>/train_root --artifact <TM>/maps/train/MAP_b4375_224
Pure numpy/pandas (either env); about 1 min for train on a local disk.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eo.terramesh_tok import clean as CL               # noqa: E402
from eo.terramesh_tok.contract import tok_dir_name     # noqa: E402

LULC = tok_dir_name("LULC")
ARM, N_CODES, TOKENS, CROP = "b4375_224", 4375, 196, 224
CHUNK = 262_144


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fork_commit() -> str:
    try:
        rev = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD", "--", "eo/scripts/build_lulcmap_root.py",
                                "eo/terramesh_tok/clean.py"]).returncode
        return rev + (" (these files modified)" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        src = REPO / "KUMA_SOURCE.txt"
        return src.read_text().split()[0] if src.is_file() else "unknown"


def check_artifact(art: Path, index_sha: str, n_rows: int) -> dict:
    m = json.loads((art / "metadata.json").read_text())
    want = {"arm": ARM, "tokens_per_sample": TOKENS, "tokenizer_id_bound": N_CODES, "crop": CROP,
            "flatten": "row-major", "dtype": "uint16", "complete": True, "index_sha256": index_sha,
            "n_rows": n_rows, "n_present": n_rows}
    bad = {k: (m.get(k), v) for k, v in want.items() if m.get(k) != v}
    if m.get("crop_window") != "train_split.crop: offset 20 of 264":
        bad["crop_window"] = (m.get("crop_window"), "train_split.crop: offset 20 of 264")
    if bad:
        raise SystemExit(f"{art}/metadata.json: {bad} (have, want)")
    return m


def scan_tokens(tokens: Path, present: Path, n_rows: int, other: Path | None) -> dict:
    t = np.load(tokens, mmap_mode="r")
    p = np.load(present, mmap_mode="r")
    if t.shape != (n_rows, TOKENS) or t.dtype != np.uint16 or p.shape != (n_rows,):
        raise SystemExit(f"{tokens}: {t.shape} {t.dtype}, present {p.shape}; want ({n_rows}, {TOKENS}) uint16")
    if not bool(np.all(p)):
        raise SystemExit(f"{present}: {int((~np.asarray(p)).sum())} rows absent")
    o = np.load(other, mmap_mode="r") if other is not None else None
    lo, hi, equal, counts = N_CODES, -1, 0, np.zeros(N_CODES, np.int64)
    for a in range(0, n_rows, CHUNK):
        x = np.asarray(t[a:a + CHUNK])
        lo, hi = min(lo, int(x.min())), max(hi, int(x.max()))
        if hi >= N_CODES:
            raise SystemExit(f"{tokens}: code {hi} >= {N_CODES}")
        counts += np.bincount(x.ravel(), minlength=N_CODES)
        if o is not None:
            equal += int((x == np.asarray(o[a:a + CHUNK])).sum())
    return {"token_min": lo, "token_max": hi, "codes_used": int((counts > 0).sum()),
            "equal_to_source_lulc": equal / (n_rows * TOKENS) if o is not None else None}


def lulc_metadata(src_meta: dict, art_meta: dict, art: Path, scan: dict, split: str, n_rows: int) -> dict:
    """The original schema; every CONTRACT_FIELD (preflight) is the same for train and val."""
    meta = {k: v for k, v in src_meta.items() if k not in ("shards", "versions", "device", "contract_git_rev",
                                                          "date", "prepare", "source")}
    fr = art_meta.get("frozen") or {}
    meta.update({
        "modality": "LULC",
        "tokenizer": {"name": "universal_B_b224_4375_long", "arm": ARM, "kind": "step1_B_maptok",
                      "weights_sha256": fr.get("weights_sha256"), "fsq_levels": [7, 5, 5, 5, 5],
                      "palette": "eo.maps.palette.UNIVERSAL", "palette_sha256": art_meta.get("palette_sha256"),
                      "assignment": art_meta.get("assignment"), "render": art_meta.get("render")},
        "codebook_size": N_CODES, "tokens_per_sample": TOKENS,
        "standardization": {"source": "none: the class map rendered as RGB in the universal palette"},
        "lulc_one_hot": False, "lulc_n_classes": 10,
        "dtype": "uint16", "precision": "fp32", "device": art_meta.get("gpu"), "batch_size": art_meta.get("batch"),
        "n_samples_total_rows": n_rows, "n_samples_present": n_rows,
        "token_min": scan["token_min"], "token_max": scan["token_max"],
        "split": split,
        "map_artifact": {"dir": str(art), "metadata_sha256": sha256(art / "metadata.json"),
                         "fork_commit": art_meta.get("fork_commit"), "written": art_meta.get("written")},
        "date": datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
    })
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["train", "val"])
    ap.add_argument("--source", required=True, type=Path, help="val_clean (val) or the train root (train)")
    ap.add_argument("--artifact", required=True, type=Path, help="U0's maps/<split>/MAP_b4375_224")
    ap.add_argument("--out", type=Path, default=None, help="default: <source>_lulcmap beside the source")
    ap.add_argument("--skip-equal-share", action="store_true", help="do not read the source's LULC tokens")
    a = ap.parse_args()
    src, art = a.source.absolute(), a.artifact.absolute()
    out = (a.out or src.parent / (src.name + CL.LULCMAP_SUFFIX)).absolute()
    if out.exists() or out.is_symlink():
        raise SystemExit(f"{out} exists: refused (nothing is overwritten)")
    if a.split == "val" and src.name != CL.CLEAN_ROOT_NAME:
        raise SystemExit(f"--split val derives from {CL.CLEAN_ROOT_NAME}, not {src.name}")
    if a.split == "train" and not (src / "build.json").is_file():
        raise SystemExit(f"{src}/build.json missing: not a consolidated train root")
    if (src / CL.LULCMAP_GATE_FILE).exists():
        raise SystemExit(f"{src} is itself a lulcmap root")

    import pandas as pd
    index = src / "tok_index.parquet"
    index_sha = sha256(index)
    n_rows = len(pd.read_parquet(index, columns=["row"]))
    art_meta = check_artifact(art, index_sha, n_rows)
    print(f"artifact {art}: complete, {n_rows:,} rows, index {index_sha[:12]} = the source's", flush=True)
    src_lulc = src / LULC
    scan = scan_tokens(art / "tokens.npy", art / "present.npy", n_rows,
                       None if a.skip_equal_share else src_lulc / "tokens.npy")
    print(f"tokens: codes {scan['token_min']}..{scan['token_max']}, {scan['codes_used']} used; "
          f"equal to the source's LULC codes: {scan['equal_to_source_lulc']}", flush=True)

    entries = sorted(e.name for e in src.iterdir())
    if LULC not in entries:
        raise SystemExit(f"{src} has no {LULC}")
    out.mkdir()
    for name in entries:
        if name == LULC:
            continue
        os.symlink(os.path.relpath(src / name, out), out / name)
    d = out / LULC
    d.mkdir()
    for f in ("tokens.npy", "present.npy"):
        os.symlink(os.path.relpath(art / f, d), d / f)
    meta = lulc_metadata(json.loads((src_lulc / "metadata.json").read_text()), art_meta, art, scan, a.split, n_rows)
    (d / "metadata.json").write_text(json.dumps(meta, indent=1) + "\n")

    # the links: every entry but LULC is the source's own file, LULC the artifact's
    linked = [n for n in entries if n != LULC]
    not_same = [n for n in linked if not os.path.samefile(out / n, src / n)]
    lulc_same = all(os.path.samefile(d / f, art / f) for f in ("tokens.npy", "present.npy"))
    lulc_not_source = not os.path.samefile(d / "tokens.npy", src_lulc / "tokens.npy")
    ok = not not_same and lulc_same and lulc_not_source
    gate = {
        "what": "Paper C C1.U: a lulcmap token root (clean.LULCMAP_GATE_FILE), written by eo/scripts/build_lulcmap_root.py",
        "pass": ok, "split": a.split, "source_root": str(src), "artifact": str(art), "rows": n_rows,
        "index_sha256": index_sha, "linked_entries": linked, "links_not_the_source": not_same,
        "lulc_is_artifact": lulc_same, "lulc_differs_from_source": lulc_not_source, "scan": scan,
        "artifact_tokens_bytes": (art / "tokens.npy").stat().st_size,
        "code": fork_commit(), "written": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (out / CL.LULCMAP_GATE_FILE).write_text(json.dumps(gate, indent=1) + "\n")
    print(("PASS" if ok else "FAIL") + f" -> {out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
