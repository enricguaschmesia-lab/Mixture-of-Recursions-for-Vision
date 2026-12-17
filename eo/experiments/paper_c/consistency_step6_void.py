#!/usr/bin/env python
"""Paper C, consistency thread, Step 6 (MM-5B's accuracy), 6.2: the dataset's void rule, gated (`.venv`, CPU).
Plan: docs/plans/paper_c_mm5b_accuracy.md, "The dataset's void rule" (16 Dec, 16:08, before any number of it); Enric's
decision of 16:06 (S' takes the token-level void rule: no loss on a map token whose 16 x 16 cell holds no labelled pixel).

    python eo/experiments/paper_c/consistency_step6_void.py mini-root          # a void mask for the 60% root (scratch)
    python eo/experiments/paper_c/consistency_step6_void.py gate [--root DIR]  # G1-G3
    python eo/experiments/paper_c/consistency_step6_void.py digest --tree T     # (G1's worker: one tree's digests)

G1  No other run moves: S's specialist config (eo_seg/mm5b_s) at seeds 42 and 43 through seg_dataset.build (the first 64
    examples of draw epochs 0 and 1, and the selection set's first 64), and H-full's MM-5B stream as thread1_mix builds it
    (spec_from_cfg on the same config, max_length None), give the same five tensors, by SHA-256, under HEAD's code (a
    `git archive` of HEAD) and under this tree; and H-full's recorded data settings and schedule (thread1_mix.plan of
    eo_consistency/hfull and its CPU smoke, the record pretrain.py writes and a resume or branch must match) are equal by
    SHA-256. Control: a planted change to the default path (one label of each example set to -100 in this tree's digest)
    is caught.
THE DESIGN. The rule is the dataset's argument `void` ("kept", the default, or "ignored"), read from seg.void by this
module's build() only: never an MM5BSpec field, because thread1_mix records a stream's spec by `asdict`, so a new field
would change H-full's recorded settings. spec_from_cfg refuses seg.void "ignored" unless build() asks (void_ok), so a
mixture, which builds its stream from spec_from_cfg, cannot drop the rule silently.
G2  Exactly the void cells change: on a root with VOID_224, seg.void "ignored" against "kept" differs only in the labels,
    exactly at the void cells' code positions of every written level, which read -100; the EO_MAP labels, inputs,
    positions, modality ids and attention masks are identical. Controls: a planted mask with one void cell changes exactly
    one label in each written level; a planted bug that also masks EO_MAP is caught.
G3  "ignored" on a root with no VOID_224 (the 60% root) is refused, and so is seg.void "ignored" on a mixture's path
    (spec_from_cfg without void_ok). Controls: the same config on the mini-root builds; build() applies the rule.
The mini-root, /data/enric/tmp/mm5b_void60/mm5b/tok, links the 60% root's files (read only) and adds the void mask
computed by consistency_step6_root.void_of_rows for its views, so G2 runs before the 5% root exists.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
GIT_REPO = Path(os.environ.get("STEP6_GIT_REPO", str(REPO)))   # HEAD for G1; a private tree (HEAD + a commit's files) names the checkout
OLD_ROOT = Path("/data/enric/data")                       # holds mm5b/tok: the 60% root (read only)
MINI = Path("/data/enric/tmp/mm5b_void60")                # holds mm5b/tok: links + VOID_224
OUT = Path("/data/enric/reports/paper_c/consistency/step6/void")
CFG = "eo_seg/mm5b_s"
TRAIN_ROOT = "/data/enric/data/TerraMesh/train_root"
N = 64


def _sha(t) -> str:
    return hashlib.sha256(np.ascontiguousarray(t.numpy()).tobytes()).hexdigest()


def _example_digest(ex: dict) -> str:
    keys = ("input_ids", "attention_mask", "labels", "position_ids", "modality_ids")
    if set(ex) != set(keys):
        raise RuntimeError(f"the example's keys are {sorted(ex)}, not the closed five")
    return hashlib.sha256("".join(_sha(ex[k]) for k in keys).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ G1's worker
def cmd_digest(a) -> int:
    tree = Path(a.tree).resolve()
    sys.path.insert(0, str(tree))
    os.chdir(tree)
    from eo.data import mm5b_dataset as M5, seg_dataset as SD, thread1_mix as TM
    assert Path(M5.__file__).resolve().is_relative_to(tree), M5.__file__
    out = {}
    plant = bool(a.plant)

    def dig(ds, idx, epoch=None):
        h = hashlib.sha256()
        if epoch is not None:
            ds.set_draw_epoch(epoch)
        for i in idx:
            ex = ds[i]
            if plant:
                lab = ex["labels"].clone()
                lab[int((lab != -100).nonzero()[0])] = -100
                ex = {**ex, "labels": lab}
            h.update(_example_digest(ex).encode())
        return h.hexdigest()

    with contextlib.redirect_stdout(sys.stderr):
        from util.env import load_dotenv
        load_dotenv()
        os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", TRAIN_ROOT)
        for name in ("eo_consistency/hfull", "eo_consistency/hfull_cpu_smoke"):
            p = TM.plan(TM.compose(name, []))
            h = hashlib.sha256(json.dumps(p.settings, sort_keys=True).encode())
            h.update(p.schedule.codes.tobytes())
            h.update(p.schedule.ordinals.tobytes())
            out[f"{name} settings+schedule"] = h.hexdigest()
        for seed in (42, 43):
            cfg = TM.compose(CFG, [f"seed={seed}"])
            tr = SD.build(cfg, "train")
            for e in (0, 1):
                out[f"S s{seed} train epoch {e}"] = dig(tr, range(N), e)
            hf = M5.MM5BDataset(M5.spec_from_cfg(cfg, "train"), max_length=None, seed=seed,
                                batch=int(cfg.get("total_batch_size") or 1))
            for e in (0, 1):
                out[f"H-full stream s{seed} epoch {e}"] = dig(hf, range(N), e)
        ev = SD.build(TM.compose(CFG, ["seed=42"]), "eval")
        out["S selection set"] = dig(ev, range(N))
        # step 7's read (consistency_step4.py, frozen; its mm5b_test_ds): the test role at length_of("123"), the
        # sequences under its formats, the prompts with and without given levels, and the step positions
        from eo.data import map_vocab as MV
        lay = MV.for_total(85680)
        sp = M5.MM5BSpec(split="test", root=Path("/data/enric/data"), base_vocab=lay.base_vocab, map_layout=lay.name,
                         fmt="mix")
        ts = M5.MM5BDataset(sp, max_length=M5.length_of("123"), seed=42, allow_test=True)
        out["step 7 test set (mix)"] = dig(ts, range(N))
        h = hashlib.sha256()
        for v in ts.views.view.values[:N]:
            v = int(v)
            for fmt in ("1", "2", "3", "123", "321", "13"):
                h.update(_example_digest(ts.sequence(v, fmt=fmt)).encode())
                ids, pos = ts.prompt(v, fmt=fmt)
                h.update((_sha(ids) + _sha(pos)).encode())
            g = {1: np.asarray(ts.maps[1][v])}
            ids, pos = ts.prompt(v, fmt="13", given=g)
            h.update((_sha(ids) + _sha(pos)).encode())
            h.update(_example_digest(ts.sequence(v, fmt="123", given=g)).encode())
        for fmt, b in (("123", 0), ("123", 2), ("3", 0), ("21", 1)):
            h.update(_sha(ts.step_positions(fmt=fmt, block=b)).encode())
        out["step 7 prompts, sequences and positions"] = h.hexdigest()
    print("DIGESTS " + json.dumps(out))
    return 0


def digests(tree: Path, plant: bool = False) -> dict:
    cmd = [sys.executable, str(Path(__file__).resolve()), "digest", "--tree", str(tree)] + (["--plant"] if plant else [])
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(tree), env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("DIGESTS ")]
    if r.returncode != 0 or not line:
        raise RuntimeError(f"digest in {tree} failed: {r.stderr[-1500:]}")
    return json.loads(line[0][8:])


# ------------------------------------------------------------------------------------------------ the mini-root
def cmd_mini_root(a) -> int:
    """Links the 60% root's files into MINI and adds VOID_224 for its views (a2seg: reads the release's masks)."""
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "eo/experiments/paper_c"))
    import consistency_step6_root as S6
    import mm5b_root as MR
    import pandas as pd
    src = OLD_ROOT / "mm5b" / "tok"
    dst = MINI / "mm5b" / "tok"
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        q = dst / p.name
        if not q.exists():
            q.symlink_to(p)
    views = pd.read_parquet(src / "views.parquet")
    v = np.zeros((len(views), S6.G * S6.G), bool)
    cache = MR.Scenes()
    t0 = time.time()
    for _, g in views.groupby("scene", sort=False):
        v[g.view.values] = S6.void_of_rows(g, cache)
    d = dst / "VOID_224"
    d.mkdir(exist_ok=True)
    np.save(d / "void.npy", v)
    (d / "metadata.json").write_text(json.dumps({"task": "mm5b", "n_views": int(len(views)), "cells": 196,
                                                 "of": str(src), "scratch": True, "seconds": time.time() - t0}))
    print(f"{dst}: VOID_224 for {len(views):,} views, void share {v.mean():.4f} ({time.time() - t0:.0f} s)")
    return 0


# ------------------------------------------------------------------------------------------------ G2, G3
def g2_check(kept: dict, ign: dict, void_row: np.ndarray, n_map: int, block: int) -> tuple:
    """(ok, n_changed): `ign` equals `kept` but for labels at the void cells' code positions of each written level."""
    for k in ("input_ids", "attention_mask", "position_ids", "modality_ids"):
        if not np.array_equal(kept[k].numpy(), ign[k].numpy()):
            return False, -1
    lk, li = kept["labels"].numpy(), ign["labels"].numpy()
    written = [j for j in range(1, 4) if block * (j + 1) <= len(lk) and lk[block * j + 1] != -100]
    want = np.zeros(len(lk), bool)
    for j in written:
        lo = block * j + 1
        want[lo: lo + n_map] = void_row
    diff = lk != li
    ok = bool(np.array_equal(diff, want & (lk != -100)) and (li[want] == -100).all())
    return ok, int(diff.sum())


def cmd_gate(a) -> int:
    sys.path.insert(0, str(REPO))
    from eo.data import mm5b_dataset as M5
    from eo.data import thread1_mix as TM
    rec = {"plan": "6.2, the dataset's void rule (16 Dec 16:08)", "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    t0 = time.time()
    # G1
    with tempfile.TemporaryDirectory(dir="/data/enric/tmp") as td:
        head = Path(td) / "head"
        head.mkdir()
        subprocess.run(f"git -C {GIT_REPO} archive HEAD | tar -x -C {head}", shell=True, check=True)
        rec["head"] = subprocess.run(["git", "-C", str(GIT_REPO), "rev-parse", "HEAD"], capture_output=True,
                                     text=True).stdout.strip()
        shutil.copy2(REPO / ".env", head / ".env")
        old = digests(head)
    new = digests(REPO)
    planted = digests(REPO, plant=True)
    rec["G1"] = {"cases": sorted(old), "equal": {k: old[k] == new.get(k) for k in old},
                 "control_planted_caught": all(planted[k] != old[k] for k in old
                                               if "settings" not in k and "prompts" not in k)}
    rec["G1"]["passes"] = bool(all(rec["G1"]["equal"].values()) and set(old) == set(new))
    # G2 on the root with VOID_224
    root = Path(a.root)
    cfg = TM.compose(CFG, ["seed=42"])

    def build(void: str, split: str = "train", r: Path = root):
        sp = M5.spec_from_cfg(cfg, "train" if split == "train" else "eval")
        sp.root = r
        return M5.MM5BDataset(sp, max_length=int(cfg.max_length), seed=42, batch=32 if split == "train" else 1,
                              void=void)

    g2 = {"examples": 0, "bad": [], "changed": 0, "void_cells_seen": 0}
    one_ok, eo_bug_caught = True, True
    for split in ("train", "val"):
        dk, di = build("kept", split), build("ignored", split)
        dk.set_draw_epoch(0)
        di.set_draw_epoch(0)
        for i in range(N):
            v = dk.view_at(i)
            ek, ei = dk[i], di[i]
            row = np.asarray(di.void[v])
            ok, n = g2_check(ek, ei, row, di.n_map, M5.BLOCK)
            g2["examples"] += 1
            g2["changed"] += max(n, 0)
            g2["void_cells_seen"] += int(row.sum())
            if not ok:
                g2["bad"].append([split, i, int(v)])
            if i < 8:
                # control 1: a mask with exactly one void cell changes exactly one label in each written level
                one = np.zeros_like(row)
                one[37] = True
                saved = di.void
                planted = np.zeros((v + 1, di.n_map), bool)
                planted[v] = one
                di.void = planted
                e1 = di[i]
                di.void = saved
                ok1, n1 = g2_check(ek, e1, one, di.n_map, M5.BLOCK)
                lv_written = sum(1 for j in range(1, 4) if M5.BLOCK * (j + 1) <= len(ek["labels"])
                                 and int(ek["labels"][M5.BLOCK * j + 1]) != -100)
                one_ok &= bool(ok1 and n1 == lv_written and lv_written > 0)
                # control 2: a bug that also masks EO_MAP must be caught by the check
                bug = {**ei, "labels": ei["labels"].clone()}
                for j in range(1, 4):
                    eo = M5.BLOCK * (j + 1) - 1
                    if eo < len(bug["labels"]) and int(ek["labels"][eo]) != -100:
                        bug["labels"][eo] = -100
                okb, _ = g2_check(ek, bug, row, di.n_map, M5.BLOCK)
                eo_bug_caught &= not okb
    g2["passes"] = not g2["bad"] and g2["void_cells_seen"] > 0
    g2["control_one_cell"] = one_ok
    g2["control_eo_bug_caught"] = eo_bug_caught
    rec["G2"] = g2
    # G3
    try:
        build("ignored", "train", OLD_ROOT)
        refused = False
    except RuntimeError:
        refused = True
    try:
        build("ignored", "train", root)
        mini_builds = True
    except Exception:
        mini_builds = False
    # and a mixture's path (spec_from_cfg without void_ok) refuses seg.void "ignored"; build()'s path takes it
    from omegaconf import OmegaConf
    vcfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))     # composed configs are struct
    vcfg.seg.root = str(root)
    OmegaConf.set_struct(vcfg, False)
    vcfg.seg.void = "ignored"
    OmegaConf.set_struct(vcfg, True)
    try:
        M5.spec_from_cfg(vcfg, "train")
        mix_refused = False
    except ValueError:
        mix_refused = True
    try:
        own = M5.build(vcfg, "train")
        own_ignores = own.void is not None
    except Exception:
        own_ignores = False
    rec["G3"] = {"refused_without_mask": refused, "control_builds_with_mask": mini_builds,
                 "mixture_refuses_ignored": mix_refused, "control_build_applies_it": own_ignores,
                 "passes": refused and mix_refused, "controls_fail": mini_builds and own_ignores}
    rec["passes"] = bool(rec["G1"]["passes"] and rec["G2"]["passes"] and rec["G3"]["passes"])
    rec["controls_fail"] = bool(rec["G1"]["control_planted_caught"] and g2["control_one_cell"]
                                and g2["control_eo_bug_caught"] and rec["G3"]["controls_fail"])
    rec["seconds"] = time.time() - t0
    rec["root"] = str(root)
    rec["tree"] = str(REPO)
    rec["tree_sha256"] = {str(f.relative_to(REPO)): hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in (REPO / "eo/data/mm5b_dataset.py", REPO / "eo/data/seg_dataset.py",
                                    REPO / "eo/data/thread1_mix.py", REPO / "eo/data/map_vocab.py", Path(__file__))}
    OUT.mkdir(parents=True, exist_ok=True)
    tag = ("gate" if root != MINI else "gate_mini") + (f"_{a.tag}" if a.tag else "")
    (OUT / f"{tag}.json").write_text(json.dumps(rec, indent=1))
    md = [f"# Step 6, 6.2: the dataset's void rule, gated on {root}", "",
          f"**Passes {rec['passes']}; every control fails {rec['controls_fail']}.**", "",
          f"- G1: {sum(rec['G1']['equal'].values())} of {len(rec['G1']['equal'])} cases equal HEAD's by SHA-256; planted "
          f"change caught {rec['G1']['control_planted_caught']}.",
          f"- G2: {g2['examples']} examples (train epoch 0 and the selection set), bad {g2['bad'][:5]}; labels changed "
          f"{g2['changed']:,} at {g2['void_cells_seen']:,} void cells; controls: one cell {g2['control_one_cell']}, "
          f"EO_MAP bug caught {g2['control_eo_bug_caught']}.",
          f"- G3: refused without VOID_224 {refused}; builds with it {mini_builds}; a mixture refuses seg.void "
          f"ignored {mix_refused}, build() applies it {own_ignores}.", f"({rec['seconds']:.0f} s)"]
    (OUT / f"{tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if rec["passes"] and rec["controls_fail"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("digest")
    p.add_argument("--tree", required=True)
    p.add_argument("--plant", action="store_true")
    sub.add_parser("mini-root")
    p = sub.add_parser("gate")
    p.add_argument("--root", default=str(MINI))
    p.add_argument("--tag", default="")
    a = ap.parse_args()
    return {"digest": cmd_digest, "mini-root": cmd_mini_root, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
