#!/usr/bin/env python
"""Paper C, C1.U (2026-12-11): the gate for U1, the base with LULC in the universal map tokenizer (.venv, CPU).

Every check is paired with a control that must FAIL (CLAUDE.md rule 2). Run from the repo root:
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_thread1u.py [--tm /data/enric/data/TerraMesh] --out <json>
    --tm names the TerraMesh dir holding val/, val_clean/, val_clean_lulcmap/, train_root(_lulcmap)/ and maps/.
    --train-root / --train-lulcmap default to <tm>/train_root and <tm>/train_root_lulcmap; --u0-reports holds U0's
    final verify records and the artifact's SHA-256 list (default: the workstation's).

  U1  Resolution (clean.resolve_token_root, train_split.resolve_train_root). clean_lulcmap resolves val to
      val_clean_lulcmap and the train root to train_root_lulcmap; original and clean resolve as before.
        | the plain train root under clean_lulcmap; the lulcmap train root under clean; a lulcmap root as
          TERRAMESH_TOK_ROOT; a copy whose gate says pass false; a copy whose gate names the other split
  U2  The roots differ from their sources in LULC_tok224 only: every other entry is the source's file, and
      LULC's tokens and presence are U0's artifact's files
        | a copy of the val root with S1GRD_tok224 pointing at DEM's
  U3  LULC's tokens: the artifact's index is the root's tok_index.parquet (SHA-256), U0's final verify passed on
      both splits, and the artifact's files are the ones it hashed; the codes are in [0, 4,375)
        | the train artifact held against val's index
  U4  The data: held-out and training items built through lm_dataset (_build_terramesh) under
      arm_b10cltrxncu_stage1 carry, at every LULC position, LULC's nc offset + the artifact's code of that row
        | the same items under arm_b10cltrxnc_stage1 (TerraMind's LULC): agreement at chance
  U5  Preflight's token-set and train-root checks pass on the lulcmap pair, with val's contract
        | a val lulcmap root whose LULC metadata is TerraMind's: the contract check fails
  U6  The configs: each U overlay differs from its original in exactly multimodal.token_set, and both build
      the same model (vocab 81,188)
        | the overlay with one more override (learning_rate)
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.chdir(REPO)

from eo.terramesh_tok import clean as CL                    # noqa: E402
from eo.terramesh_tok import train_split as TS              # noqa: E402
from eo.terramesh_tok.contract import tok_dir_name          # noqa: E402

CONF = REPO / "conf/pretrain_vision/eo_terramesh"
U = {"stage1": ("arm_b10cltrxncu_stage1", "arm_b10cltrxnc_stage1"),
     "stage2": ("arm_b10cltrxncu_vanilla", "arm_b10cltrxnc_vanilla")}
LULC = tok_dir_name("LULC")
RESULTS: list = []


def record(name: str, ok: bool, detail: str) -> bool:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
    return ok


def refused(fn, *a, **k) -> str | None:
    """The refusal's first line, or None if the call went through."""
    try:
        fn(*a, **k)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        return str(e).splitlines()[0][:160]
    return None


def link_copy(root: Path, dst: Path, replace: dict | None = None, gate: dict | None = None) -> Path:
    """dst: every entry of root as an absolute symlink, except those in replace (name -> target) and the gate."""
    dst.mkdir(parents=True)
    for e in sorted(root.iterdir()):
        if e.name == CL.LULCMAP_GATE_FILE and gate is not None:
            continue
        os.symlink((replace or {}).get(e.name, e.resolve()), dst / e.name)
    if gate is not None:
        (dst / CL.LULCMAP_GATE_FILE).write_text(json.dumps(gate))
    return dst


def compose(name: str, overrides: dict | None = None) -> dict:
    from eo.train.preflight import _compose_config
    cfg = _compose_config(CONF / f"{name}.yaml", overrides or {})
    if cfg is None:
        raise SystemExit(f"{name}: Hydra composition failed")
    return cfg


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{p}{k}."))
        else:
            out[f"{p}{k}"] = v
    return out


def u1(tm: Path, tr: Path, trl: Path, tmp: Path):
    val = tm / "val"
    got = {ts: CL.resolve_token_root(val, ts) for ts in CL.TOKEN_SETS}
    record("U1 val resolution", got["clean_lulcmap"] == tm / "val_clean_lulcmap" and got["clean"] == tm / "val_clean"
           and got["original"] == val, f"{ {k: str(v) for k, v in got.items()} }")
    ok = TS.resolve_train_root(str(trl), "clean_lulcmap") == trl and TS.resolve_train_root(str(tr), "clean") == tr
    record("U1 train resolution", ok, f"clean_lulcmap -> {trl.name}; clean -> {tr.name}")
    gate = json.loads((trl / CL.LULCMAP_GATE_FILE).read_text())
    bad_pass = link_copy(trl, tmp / "u1_pass" / "train_root_lulcmap", gate={**gate, "pass": False})
    bad_split = link_copy(trl, tmp / "u1_split" / "train_root_lulcmap", gate={**gate, "split": "val"})
    ctl = {
        "plain root under clean_lulcmap": refused(TS.resolve_train_root, str(tr), "clean_lulcmap"),
        "lulcmap root under clean": refused(TS.resolve_train_root, str(trl), "clean"),
        "lulcmap root as TERRAMESH_TOK_ROOT": refused(CL.resolve_token_root, tm / "val_clean_lulcmap", "clean_lulcmap"),
        "gate pass false": refused(TS.resolve_train_root, str(bad_pass), "clean_lulcmap"),
        "gate of another split": refused(TS.resolve_train_root, str(bad_split), "clean_lulcmap"),
    }
    record("U1 control: five refusals", all(ctl.values()), json.dumps(ctl))


def only_lulc_differs(root: Path, source: Path, artifact: Path) -> list:
    """What differs from the rule: entries that are not the source's, and LULC not the artifact's."""
    wrong = []
    names = {e.name for e in source.iterdir()} | {e.name for e in root.iterdir()} - {CL.LULCMAP_GATE_FILE}
    for n in sorted(names):
        if n == LULC:
            for f in ("tokens.npy", "present.npy"):
                if not os.path.samefile(root / n / f, artifact / f):
                    wrong.append(f"{n}/{f}")
        elif not ((root / n).exists() and (source / n).exists() and os.path.samefile(root / n, source / n)):
            wrong.append(n)
    return wrong


def u2(tm: Path, tr: Path, trl: Path, tmp: Path):
    w_val = only_lulc_differs(tm / "val_clean_lulcmap", tm / "val_clean", tm / "maps/val/MAP_b4375_224")
    w_tr = only_lulc_differs(trl, tr, tm / "maps/train/MAP_b4375_224")
    record("U2 the roots differ in LULC only", not w_val and not w_tr, f"val: {w_val}; train: {w_tr}")
    sw = link_copy(tm / "val_clean_lulcmap", tmp / "u2" / "val_clean_lulcmap",
                   replace={"S1GRD_tok224": (tm / "val_clean/DEM_tok224").resolve()})
    w = only_lulc_differs(sw, tm / "val_clean", tm / "maps/val/MAP_b4375_224")
    record("U2 control: S1GRD swapped for DEM", w == ["S1GRD_tok224"], f"found {w}")


def u3(tm: Path, tr: Path, trl: Path, rep: Path):
    from eo.scripts.build_lulcmap_root import sha256
    sums = dict(reversed(l.split()) for l in (rep / "local_sha256.txt").read_text().splitlines())
    detail, ok = [], True
    for split, root in (("val", tm / "val_clean_lulcmap"), ("train", trl)):
        art = tm / f"maps/{split}/MAP_b4375_224"
        m = json.loads((art / "metadata.json").read_text())
        v = json.loads((rep / f"verify_{split}_final.json").read_text())
        idx = sha256(root / "tok_index.parquet")
        tok = sha256(art / "tokens.npy")
        gate = json.loads((root / CL.LULCMAP_GATE_FILE).read_text())
        this = (m["index_sha256"] == idx and v.get("pass") is True and tok == sums[f"{split}/MAP_b4375_224/tokens.npy"]
                and gate["scan"]["token_max"] < 4375 and gate["scan"]["token_min"] >= 0)
        ok &= this
        detail.append(f"{split}: index {idx[:12]}, U0 verify {v.get('pass')}, tokens {tok[:12]}, "
                      f"codes {gate['scan']['token_min']}..{gate['scan']['token_max']}")
    record("U3 LULC tokens and their alignment", ok, "; ".join(detail))
    m = json.loads((tm / "maps/train/MAP_b4375_224/metadata.json").read_text())
    record("U3 control: the train artifact against val's index",
           m["index_sha256"] != sha256(tm / "val_clean_lulcmap/tok_index.parquet"), "index hashes differ")


def lulc_agreement(cfg: dict, tm: Path, want: str, art: np.ndarray, n: int) -> tuple:
    from omegaconf import OmegaConf
    from lm_dataset.load_dataset import _build_terramesh
    from eo.data import eo_vocab_nc as V
    c = OmegaConf.create(cfg)
    ds = _build_terramesh(c, c.multimodal, str(tm / "val"), want=want)
    lo = V.MODALITIES["LULC"].codebook_offset
    mid = V.MODALITY_TO_ID["LULC"]
    pos = np.linspace(0, len(ds) - 1, n).astype(np.int64)
    eq = tot = items = 0
    for p in pos:
        item = ds[int(p)]
        ids, mods = item["input_ids"].numpy(), item["modality_ids"].numpy()
        sel = (mods == mid) & (ids >= lo) & (ids < lo + 4375)
        k = int(sel.sum())
        if k == 0:
            continue
        items += 1
        codes = ids[sel] - lo
        want_codes = np.asarray(art[int(ds.rows[p])][:k], dtype=np.int64)
        eq += int((codes == want_codes).sum())
        tot += k
    return eq, tot, items, len(ds)


def u4(tm: Path, trl: Path, tr: Path, n: int):
    for want, env_root, split in (("eval", None, "val"), ("train", trl, "train")):
        art = np.load(tm / f"maps/{split}/MAP_b4375_224/tokens.npy", mmap_mode="r")
        if env_root is not None:
            os.environ["TERRAMESH_TRAIN_TOK_ROOT"] = str(env_root)
        eq, tot, items, nds = lulc_agreement(compose(U["stage1"][0]), tm, want, art, n)
        record(f"U4 {want} items carry the artifact's LULC codes", tot > 0 and eq == tot,
               f"{eq:,} of {tot:,} LULC positions over {items} of {n} items with LULC ({nds:,} in the set)")
        if env_root is not None:
            os.environ["TERRAMESH_TRAIN_TOK_ROOT"] = str(tr)
        eq, tot, items, _ = lulc_agreement(compose(U["stage1"][1]), tm, want, art, n)
        record(f"U4 control: {want} items under TerraMind's LULC", tot > 0 and eq / tot < 0.01,
               f"{eq:,} of {tot:,} equal ({eq / max(tot, 1):.5f})")


def u5(tm: Path, trl: Path, tmp: Path):
    from eo.train.preflight import PreflightContext, check_token_set, check_train_root
    cfgp = CONF / f"{U['stage1'][0]}.yaml"
    env = {**os.environ, "TERRAMESH_TOK_ROOT": str(tm / "val"), "TERRAMESH_TRAIN_TOK_ROOT": str(trl)}
    ctx = PreflightContext(gpu_alias="titanx", run_dir=tmp / "run", config_path=cfgp, env=env, check_torch=False)
    a, b = check_token_set(ctx), check_train_root(ctx)
    record("U5 preflight: token set and train root", a.ok and b.ok, f"{a.detail} | {b.detail}")
    # control: a TM dir whose val lulcmap root carries TerraMind's LULC metadata
    fake = tmp / "u5_tm"
    fake.mkdir()
    for n in ("val", "val_clean"):
        os.symlink((tm / n).resolve(), fake / n)
    root = link_copy(tm / "val_clean_lulcmap", fake / "val_clean_lulcmap", replace={LULC: tmp / "u5_lulc"})
    (tmp / "u5_lulc").mkdir()
    for f in ("tokens.npy", "present.npy"):
        os.symlink((tm / "val_clean_lulcmap" / LULC / f).resolve(), tmp / "u5_lulc" / f)
    shutil.copy(tm / "val_clean" / LULC / "metadata.json", tmp / "u5_lulc" / "metadata.json")
    ctx2 = PreflightContext(gpu_alias="titanx", run_dir=tmp / "run", config_path=cfgp,
                            env={**env, "TERRAMESH_TOK_ROOT": str(fake / "val")}, check_torch=False)
    c = check_train_root(ctx2)
    record("U5 control: val's LULC metadata TerraMind's", not c.ok and "differ" in c.detail, c.detail[:200])


def u6():
    detail, ok = [], True
    for stage, (u, o) in U.items():
        over = {"pretrain_init.from_stage1": "/x/checkpoint-330"} if stage == "stage2" else {}
        fu, fo = flat(compose(u, over)), flat(compose(o, over))
        diff = sorted(k for k in set(fu) | set(fo) if fu.get(k) != fo.get(k))
        this = diff == ["multimodal.token_set"] and fu["multimodal.token_set"] == "clean_lulcmap" \
            and fo["multimodal.token_set"] == "clean" and fu["model_config.vocab_size"] == 81188
        ok &= this
        detail.append(f"{stage}: {diff}")
    record("U6 the overlays differ in token_set only", ok, "; ".join(detail))
    fu = flat(compose(U["stage1"][0], {"learning_rate": 1e-3}))
    fo = flat(compose(U["stage1"][1]))
    diff = sorted(k for k in set(fu) | set(fo) if fu.get(k) != fo.get(k))
    record("U6 control: one stray override", diff != ["multimodal.token_set"] and "learning_rate" in diff, f"{diff}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tm", type=Path, default=Path("/data/enric/data/TerraMesh"))
    ap.add_argument("--train-root", type=Path, default=None)
    ap.add_argument("--train-lulcmap", type=Path, default=None)
    ap.add_argument("--items", type=int, default=64, help="items per split for U4")
    ap.add_argument("--u0-reports", type=Path, default=Path("/data/enric/reports/paper_c/c1u/final"),
                    help="U0's verify_{train,val}_final.json and local_sha256.txt")
    ap.add_argument("--only", default=None, help="comma list of U1..U6")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tm = a.tm
    tr = a.train_root or tm / "train_root"
    trl = a.train_lulcmap or tm / "train_root_lulcmap"
    only = set(a.only.split(",")) if a.only else None
    with tempfile.TemporaryDirectory(prefix="vt1u_") as t:
        tmp = Path(t)
        steps = {"U1": lambda: u1(tm, tr, trl, tmp), "U2": lambda: u2(tm, tr, trl, tmp), "U3": lambda: u3(tm, tr, trl, a.u0_reports),
                 "U4": lambda: u4(tm, trl, tr, a.items), "U5": lambda: u5(tm, trl, tmp), "U6": u6}
        for k, f in steps.items():
            if only is None or k in only:
                f()
    n_ok = sum(r["pass"] for r in RESULTS)
    doc = {"what": "verify_thread1u.py (Paper C C1.U)", "pass": n_ok == len(RESULTS), "n": len(RESULTS),
           "n_pass": n_ok, "results": RESULTS, "tm": str(tm),
           "written": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{n_ok} of {len(RESULTS)} pass -> {a.out}")
    return 0 if doc["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
