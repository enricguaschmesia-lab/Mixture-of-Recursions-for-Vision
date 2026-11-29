#!/usr/bin/env python
"""A2 universal map tokenizer, U2's data (plan: docs/plans/a2_universal_map_tokenizer.md, "U2", pre-registered
2026-11-28): the canonical-pure-code (CP) roots of PASTIS-7's pilots. `a2seg` or `.venv`, CPU. No test view is read.

    python eo/experiments/segmentation/umt_u2_prep.py cp-root --arm b4375_224 --name cp_b4375     # U2a's root
    python eo/experiments/segmentation/umt_u2_prep.py cp-root --arm b15360_224 --name cp_b15360   # U2c's root
    python eo/experiments/segmentation/umt_u2_prep.py check --arm b4375_224 --name cp_b4375       # ZU2's root checks

A CP root is /data/enric/data/geobench2_umt/<name>/pastis/tok/: every entry of the PASTIS root as a symlink to the
original, except MAP_<arm>/, a real directory holding
  tokens.npy     the arm's tokens with every pure block (every canvas pixel of its 16-px block one label, the label
                 crop and dihedral variant of the view, upsampled nearest to 224 as palette.render does) rewritten to
                 its class's table code; mixed blocks, test views and absent rows unchanged
  present.npy    the original's (a symlink)
  metadata.json  the original's, plus "umt_cp": the table, its source, the counts, the original tokens' SHA-256
The table (U1's definition, on the maps the fine-tune trains on): per class, the most common code among the pure blocks
of the pinned training views at k = 0; ties to the smaller id.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from eo.geobench import s2 as G  # noqa: E402
from eo.maps import palette as P, sets  # noqa: E402

SRC = Path("/data/enric/data/geobench2/pastis/tok")
DST = Path("/data/enric/data/geobench2_umt")
CANVAS, GRID = 224, 14
N_CLS = 20


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def view_pure(views: pd.DataFrame, chunk: int = 2048):
    """Yield (view ids, pure (n, 196) bool, label of a pure block (n, 196), -1 if mixed) for PASTIS views (train or
    val; Step 1's fixed sets hold the same masks as the PASTIS-R sources tokenize_maps reads)."""
    labs = {}
    for split in ("train", "val"):
        lab, ids = sets.load("pastis", split)
        labs[split] = (lab, {int(i): n for n, i in enumerate(ids)})
    for s in range(0, len(views), chunk):
        part = views.iloc[s:s + chunk]
        crops = []
        for v in part.itertuples():
            lab, row = labs[v.split]
            x = np.asarray(lab[row[int(v.sample_id)]])[v.y0:v.y0 + v.size, v.x0:v.x0 + v.size]
            crops.append(G.dihedral(x, int(v.k)))
        x = torch.from_numpy(np.stack(crops).astype(np.int64))[:, None].float()
        cv = F.interpolate(x, size=(CANVAS, CANVAS), mode="nearest")[:, 0].long()
        b = cv.reshape(len(cv), GRID, 16, GRID, 16).permute(0, 1, 3, 2, 4).reshape(len(cv), GRID * GRID, 256)
        lo, hi = b.min(-1).values, b.max(-1).values
        pure = (lo == hi).numpy()
        yield part.view.values, pure, np.where(pure, lo.numpy(), -1)


def table(arm: str, views: pd.DataFrame, tok: np.ndarray) -> tuple[dict, dict]:
    tr0 = views[(views.split == "train") & views.in_pinned & (views.k == 0)]
    n_codes = int(tok.max()) + 1
    joint = np.zeros((N_CLS, max(n_codes, 1)), np.int64)
    for vid, pure, lab in view_pure(tr0):
        codes = np.asarray(tok[vid]).astype(np.int64)
        m = pure
        joint += np.bincount(lab[m] * n_codes + codes[m], minlength=N_CLS * n_codes).reshape(N_CLS, n_codes)
    tab, counts = {}, {}
    for c in range(N_CLS):
        if joint[c].sum():
            tab[c] = int(np.argmax(joint[c]))
            counts[c] = {"pure_blocks": int(joint[c].sum()), "distinct_codes": int((joint[c] > 0).sum()),
                         "top_share": float(joint[c].max() / joint[c].sum())}
    return tab, counts


def cmd_cp_root(a):
    src_map = SRC / f"MAP_{a.arm}"
    root = DST / a.name / "pastis" / "tok"
    if root.exists():
        raise SystemExit(f"{root} exists: a CP root is never rebuilt in place")
    views = pd.read_parquet(SRC / "views.parquet").sort_values("view")
    tok = np.load(src_map / "tokens.npy", mmap_mode="r")
    present = np.load(src_map / "present.npy")
    tab, counts = table(a.arm, views, tok)
    new = np.array(tok)                                         # a copy
    rows = views[views.split.isin(["train", "val"])]
    changed = untabled = pure_n = 0
    for vid, pure, lab in view_pure(rows):
        for c in np.unique(lab[pure]):
            m = pure & (lab == c)
            if int(c) in tab:
                sel = new[vid]
                before = sel.copy()
                sel[m] = tab[int(c)]
                changed += int((sel != before).sum())
                new[vid] = sel
            else:
                untabled += int(m.sum())
        pure_n += int(pure.sum())
    root.mkdir(parents=True)
    for e in sorted(os.listdir(SRC)):
        if e != f"MAP_{a.arm}":
            os.symlink(SRC / e, root / e)
    d = root / f"MAP_{a.arm}"
    d.mkdir()
    np.save(d / "tokens.npy", new.astype(tok.dtype))
    os.symlink(src_map / "present.npy", d / "present.npy")
    meta = json.loads((src_map / "metadata.json").read_text())
    meta["umt_cp"] = {"plan": "docs/plans/a2_universal_map_tokenizer.md, U2 (pre-registered 2026-11-28)",
                      "table_source": "PASTIS pinned training views, k = 0; per class the most common pure code",
                      "table": {str(k): v for k, v in tab.items()}, "table_counts": {str(k): v for k, v in counts.items()},
                      "original_tokens_sha256": sha(src_map / "tokens.npy"), "pure_blocks_train_val": pure_n,
                      "tokens_changed": changed, "pure_untabled": untabled,
                      "rows_present": int(present.sum()), "test_rows_unchanged": True}
    (d / "metadata.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"root": str(root), "changed": changed, "pure_blocks": pure_n, "untabled": untabled,
                      "classes_tabled": len(tab), "tokens_sha256": sha(d / "tokens.npy")}, indent=1))


def check_root(arm: str, name: str, tamper: str | None = None) -> dict:
    """ZU2's root checks; tamper in {None, 'input', 'remap'} applies a deliberately broken copy in memory."""
    root = DST / name / "pastis" / "tok"
    src_map, d = SRC / f"MAP_{arm}", root / f"MAP_{arm}"
    out = {}
    if tamper == "input":                   # control: a scratch copy of the root's links with one input link moved
        scratch = Path(os.environ.get("UMT_SCRATCH", "/tmp")) / f"umt_ctrl_{name}" / "tok"
        if scratch.exists():
            for e in os.listdir(scratch):
                (scratch / e).unlink()
        scratch.mkdir(parents=True, exist_ok=True)
        for e in sorted(os.listdir(root)):
            tgt = os.readlink(root / e) if (root / e).is_symlink() else str(root / e)
            if e == "S2L2A_tok224":
                tgt = str(SRC / "S2L2A_tok128")             # the wrong inputs: PASTIS's native-128 tokens
            os.symlink(tgt, scratch / e)
        link_root = scratch
    else:
        link_root = root
    # every entry of the CP root but MAP_<arm> is a link to the original root's entry of the same name (entries added
    # to today's root after the CP root was built are not its business), and the entries a cell reads are all there
    need = {"inputs.parquet", "views.parquet", "S2L2A_tok224", "MAP_aligned", f"MAP_{arm}"}
    have = set(os.listdir(link_root))
    links_ok = need <= have
    for e in sorted(have - {f"MAP_{arm}"}):
        p = link_root / e
        links_ok &= p.is_symlink() and Path(os.readlink(p)) == SRC / e
    out["inputs_are_the_originals"] = bool(links_ok)
    meta = json.loads((d / "metadata.json").read_text())["umt_cp"]
    tab = {int(k): v for k, v in meta["table"].items()}
    if tamper == "remap":                                       # control: one class written as another class's code
        ks = sorted(tab)
        tab = dict(tab)
        tab[ks[0]], tab[ks[1]] = tab[ks[1]], tab[ks[0]]
    views = pd.read_parquet(SRC / "views.parquet").sort_values("view")
    old = np.load(src_map / "tokens.npy", mmap_mode="r")
    new = np.load(d / "tokens.npy", mmap_mode="r")
    ok_pure = ok_mixed = True
    n_pure = 0
    for vid, pure, lab in view_pure(views[views.split.isin(["train", "val"])]):
        o, n = np.asarray(old[vid]), np.asarray(new[vid])
        want = o.copy()
        for c, code in tab.items():
            want[pure & (lab == c)] = code
        ok_pure &= bool((n[pure] == want[pure]).all())
        ok_mixed &= bool((n[~pure] == o[~pure]).all())
        n_pure += int(pure.sum())
    test = views[~views.split.isin(["train", "val"])].view.values
    out["pure_blocks_rewritten_to_table"] = ok_pure
    out["mixed_blocks_unchanged"] = ok_mixed
    out["test_rows_unchanged"] = bool((np.asarray(old[test]) == np.asarray(new[test])).all())
    out["original_sha_recorded"] = meta["original_tokens_sha256"] == sha(src_map / "tokens.npy")
    out["pass"] = all(v for k, v in out.items())
    return out


def cmd_check(a):
    res = {"root": check_root(a.arm, a.name)}
    res["control_input"] = check_root(a.arm, a.name, tamper="input")
    res["control_remap"] = check_root(a.arm, a.name, tamper="remap")
    res["pass"] = res["root"]["pass"] and not res["control_input"]["pass"] and not res["control_remap"]["pass"]
    print(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("cp-root", "check"):
        s = sub.add_parser(c)
        s.add_argument("--arm", required=True)
        s.add_argument("--name", required=True)
    a = ap.parse_args()
    {"cp-root": cmd_cp_root, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
