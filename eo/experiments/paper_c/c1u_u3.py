#!/usr/bin/env python
"""Paper C, Thread 1, C1.U's U3 (S-U, 2026-12-13): the map base with the task maps on LULC's rows, its gate, and the
map scoring re-rooted for a Kuma node.

U's design (docs plan, C1.U, "The design") puts the task maps' codes on LULC's own rows (the layout `map_cu`): in U the
universal tokenizer writes LULC, so a map code c is LULC's code c, and its row was trained through U's pretraining.
S-U's map runs never see a LULC token (their sequences hold S2L2A, S1GRD or DEM and the map), so for them map_cu is
the compact table map_c with two blocks of rows exchanged:

    map_c's map slot [81,296, 85,671)  <->  LULC's slot [76,800, 81,175)

Swapping those 4,375 rows of the tied table in N6-U's map_c extension gives a base where the map slot holds LULC's
trained rows and LULC's slot holds the extension's draw. Every map tool then runs unchanged at map_c's ids. The
softmax is invariant under a permutation of its columns, and LoRA on the map table trains the rows after the base
vocabulary (eo/finetune/init.frozen_rows), which after the swap are LULC's rows and the 9 map tokens: so a map_c run
on the swapped base is a map_cu run, up to the order of the sums in the softmax. `check` holds that equivalence on
real sequences of every task.

    swap --pre DIR --out DIR            the swapped base: weights, config, generation config, extension.json (the
                                        pre-swap record with the new weights hash and a `row_swap` block) and
                                        extension_preswap.json (the original)
    check --pre DIR --swapped DIR --n6-map DIR --ben DIR --u2 CKPT [--seg-root R] [--out F]   the CPU gate, S0-S6
    score [--frozen-root R] [--seg-root R] [--maps-root R] -- <step52_score.py args>   A2's scorer, re-rooted for
                                        another machine (the frozen tokenizers, the token root, the label sets)

.venv for swap and check (CPU); `score` in the a2seg environment (on Kuma: venv_a2seg).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

EMB = "model.embed_tokens.weight"
SEG_CONFIGS = {"p7": "eo_seg/s70j_b4375", "c12": "eo_seg/s70j3_c12_b4375", "ks": "eo_seg/umt_kurosiwo"}
BEN_CONFIG = "eo_ben/benv2_opt_d8"
SEG_ROOT = Path("/data/enric/data/geobench2")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def slots():
    """(LULC's slot, the map slot, n codes), from the registries: nc's LULC and map_c's b4375_224."""
    from eo.data import eo_vocab_nc as V, map_vocab as MV
    lc = MV.LAYOUT_C
    m = V.MODALITIES["LULC"]
    lo, n = int(m.codebook_offset), int(m.codebook_size)
    mlo, mn = lc.slots["b4375_224"] if isinstance(lc.slots, dict) else lc.record()["slots"]["b4375_224"]
    if n != mn:
        raise SystemExit(f"LULC has {n} codes, the map slot {mn}: no exchange")
    if not (lo + n <= mlo or mlo + n <= lo):
        raise SystemExit("the two slots overlap")
    return (lo, lo + n), (int(mlo), int(mlo) + n), n


def perm(total: int):
    """Column j of the swapped table is column perm[j] of the pre-swap table (an involution)."""
    import torch
    (a, b), (c, d), n = slots()
    p = torch.arange(total)
    p[a:b] = torch.arange(c, d)
    p[c:d] = torch.arange(a, b)
    return p


# ------------------------------------------------------------------------------------------------------------ swap
def cmd_swap(a) -> int:
    from safetensors.torch import load_file, save_file
    pre, out = a.pre, a.out
    if out.exists():
        raise SystemExit(f"{out} exists")
    doc = json.loads((pre / "extension.json").read_text())
    wf = pre / doc["weights_file"]
    if sha256(wf) != doc["weights_sha256"]:
        raise SystemExit(f"{wf} does not hash to its extension.json")
    if doc.get("layout") != "map_c":
        raise SystemExit(f"{pre}: layout {doc.get('layout')!r}, not map_c")
    st = load_file(str(wf))
    t = st[EMB]
    p = perm(t.shape[0])
    st[EMB] = t[p].contiguous()
    tmp = out.with_name(".incoming_" + out.name)
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    save_file(st, str(tmp / doc["weights_file"]), metadata={"format": "pt"})
    for f in ("config.json", "generation_config.json"):
        if (pre / f).exists():
            shutil.copy2(pre / f, tmp / f)
    shutil.copy2(pre / "extension.json", tmp / "extension_preswap.json")
    (lu, mp, n) = slots()
    new = dict(doc)
    new["weights_sha256"] = sha256(tmp / doc["weights_file"])
    new["row_swap"] = {
        "what": "C1.U's map_cu for S-U: the tied table's map slot and LULC's slot exchanged, so the task maps' codes "
                "read and write LULC's trained rows (eo/experiments/paper_c/c1u_u3.py swap); every other tensor and "
                "row unchanged. The identity check above is the pre-swap extension's; the swap's own check is "
                "c1u_u3.py check (S1-S3).",
        "lulc_slot": list(lu), "map_slot": list(mp), "n_rows": n,
        "pre_swap_weights_sha256": doc["weights_sha256"], "pre_swap_dir": str(pre),
    }
    (tmp / "extension.json").write_text(json.dumps(new, indent=1) + "\n")
    tmp.rename(out)
    print(f"wrote {out}: weights {new['weights_sha256'][:12]} (pre-swap {doc['weights_sha256'][:12]}), rows {lu} <-> {mp}")
    return 0


# ----------------------------------------------------------------------------------------------------------- check
RESULTS = []


def record(name, ok, detail):
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def _seg_overrides(cfg_key: str, init: Path, seg_root: Path):
    return [f"finetune.init_from={init}", "model_config.vocab_size=85680", f"seg.root={seg_root}"]


def s0_scan(seg_root: Path):
    """S0: no map-task sequence holds a LULC id (the swap's premise), train epoch 0 and val, every task; every one holds
    map ids. Control: a LULC id planted in one sequence is found."""
    import torch
    from eo.data import seg_dataset as SD
    from eo.generate.conditional import build_model
    (a, b), (c, d), n = slots()
    for key, conf in SEG_CONFIGS.items():
        _, cfg = build_model(conf, None, device="cpu",
                             overrides=["model_config.vocab_size=85680", f"seg.root={seg_root}"])
        for want in ("train", "eval"):
            ds = SD.build(cfg, want)
            n_items, lulc, mapped, first = len(ds), 0, 0, None
            for i in range(n_items):
                ids = ds[i]["input_ids"]
                lulc += int(((ids >= a) & (ids < b)).sum())
                mapped += int(((ids >= c) & (ids < d)).sum())
                if first is None:
                    first = ids.clone()
            record(f"S0 {key} {want}: no LULC id in {n_items} sequences", lulc == 0 and mapped > 0,
                   f"LULC ids {lulc}, map ids {mapped}")
        planted = first.clone()
        planted[len(planted) // 2] = a + 7
        found = int(((planted >= a) & (planted < b)).sum())
        record(f"S0 {key} control: a planted LULC id is found", found == 1, f"found {found}")


def s1_rows(pre: Path, sw: Path):
    """S1: the swapped table is the pre-swap table with the two slots exchanged, every other row and tensor bit-equal.
    Control: the pre-swap table against itself under the same expectation."""
    import torch
    from safetensors.torch import load_file
    P, S = load_file(str(pre / "model.safetensors")), load_file(str(sw / "model.safetensors"))
    p = perm(P[EMB].shape[0])
    rest = sorted(k for k in P if k != EMB)
    same = set(P) == set(S) and all(torch.equal(P[k], S[k]) for k in rest)
    tab = torch.equal(S[EMB], P[EMB][p])
    moved = int((S[EMB] != P[EMB]).any(1).sum())
    record("S1 rows exchanged, all else equal", same and tab and moved == 2 * slots()[2],
           f"{len(rest)} other tensors equal: {same}; table = pre[perm]: {tab}; rows that differ {moved}")
    ctl = torch.equal(P[EMB], P[EMB][p])
    record("S1 control: the pre-swap table is not its own exchange", not ctl, f"equal: {ctl}")


def _model(conf: str, init: Path, seg_root: Path):
    from eo.finetune.init import build_finetuned
    return build_finetuned(conf, None, device="cpu", overrides=_seg_overrides(conf, init, seg_root))


def s2_equiv(pre: Path, sw: Path, seg_root: Path, n_rows: int = 2):
    """S2: on val sequences of each task, the swapped base's logits equal the pre-swap base's on the same sequence with
    every map code moved to LULC's slot, columns exchanged (fp32, CPU, within 1e-4). Control: the pre-swap base on
    the sequence as it is (map_c's own meaning) differs from the swapped base."""
    import torch
    from eo.data import seg_dataset as SD
    (a, b), (c, d), n = slots()
    torch.set_grad_enabled(False)
    for key, conf in SEG_CONFIGS.items():
        mp, cfg = _model(conf, pre, seg_root)
        ms, _ = _model(conf, sw, seg_root)
        ds = SD.build(cfg, "eval")
        p = perm(int(mp.config.vocab_size))
        worst, ctl = 0.0, 0.0
        for i in range(n_rows):
            it = ds[i]
            ids = it["input_ids"][None]
            am = it["attention_mask"][None]
            pos = it["position_ids"][None]
            remap = ids.clone()
            inmap = (ids >= c) & (ids < d)
            remap[inmap] = ids[inmap] - c + a
            ls = ms(input_ids=ids, attention_mask=am, position_ids=pos).logits[0].float()
            lp = mp(input_ids=remap, attention_mask=am, position_ids=pos).logits[0].float()
            lp0 = mp(input_ids=ids, attention_mask=am, position_ids=pos).logits[0].float()
            keep = am[0].bool()
            worst = max(worst, float((ls[keep] - lp[keep][:, p]).abs().max()))
            ctl = max(ctl, float((ls[keep] - lp0[keep]).abs().max()))
        record(f"S2 {key}: swapped = map_cu by permutation", worst <= 1e-4,
               f"max |dlogit| {worst:.2e} over {n_rows} val rows (tol 1e-4)")
        record(f"S2 {key} control: the pre-swap base as map_c", ctl > 0.1, f"max |dlogit| {ctl:.3f}")


def s3_trainable(sw: Path, n6map: Path, pre: Path, seg_root: Path):
    """S3: under the S overlays' LoRA, the trainable rows are LULC's trained rows (then the 9 map tokens), as the init
    path builds them. Control: N6's map base, whose trainable rows are the extension's draw."""
    import torch
    from safetensors.torch import load_file
    from eo.finetune import init as FI
    from eo.finetune import lora as LR
    from eo.generate.conditional import build_model
    (a, b), (c, d), n = slots()
    P = load_file(str(pre / "model.safetensors"))[EMB]
    for base, name, want_lulc in ((sw, "swapped", True), (n6map, "N6's map base (control)", False)):
        model, cfg = build_model(SEG_CONFIGS["p7"], None, device="cpu",
                                 overrides=_seg_overrides("p7", base, seg_root))
        rep = FI.init_from(model, cfg)
        split = [m for m in model.modules() if isinstance(m, LR.SplitEmbedding)]
        new = split[0].new.detach() if split else None
        lulc = new is not None and new.shape[0] == d - c + 9 and torch.equal(new[:n], P[a:b])
        tokens = new is not None and torch.equal(new[n:], P[d:])
        if want_lulc:
            record("S3 the trainable rows are LULC's trained rows and the 9 map tokens", lulc and tokens,
                   f"{len(split)} split table(s), {None if new is None else tuple(new.shape)} trainable rows; LULC's: "
                   f"{lulc}; map tokens: {tokens}; trainable params {rep['trainable_params']:,}")
        else:
            record("S3 control: N6's map base trains its draw", not lulc,
                   f"its trainable rows equal U's LULC rows: {lulc}")


def s4_preflight(sw: Path, pre: Path, ben: Path, seg_root: Path):
    """S4: preflight's config and init-from checks pass on the three S overlays (swapped base) and BEN's (U's BEN
    base). Controls: the swapped weights under the pre-swap extension.json; BEN's base under a map overlay."""
    import os
    from eo.train import preflight as PF

    def run(config: str, init: Path, vocab: int, extra=None):
        ov = {"model_config.vocab_size": vocab, "finetune.init_from": str(init)}
        ov.update(extra or {})
        ctx = PF.PreflightContext(gpu_alias="titanx", run_dir=Path("/data/enric/tmp/none"),
                                  config_path=REPO / "conf/pretrain_vision" / f"{config}.yaml", check_torch=False,
                                  overrides=ov)
        return PF.check_config(ctx), PF.check_init_from(ctx)

    res = {k: run(c, sw, 85680, {"seg.root": str(seg_root)}) for k, c in SEG_CONFIGS.items()}
    record("S4 preflight on the S overlays, swapped base", all(x.ok and y.ok for x, y in res.values()),
           "; ".join(f"{k}: {x.ok}/{y.ok} {y.detail[:60]}" for k, (x, y) in res.items()))
    bx, by = run(BEN_CONFIG, ben, 81296)
    record("S4 preflight on BEN's overlay, U's BEN base", bx.ok and by.ok, by.detail[:120])
    with tempfile.TemporaryDirectory(dir="/data/enric/tmp") as td:
        t = Path(td)
        for f in ("config.json", "generation_config.json"):
            if (sw / f).exists():
                os.symlink(sw / f, t / f)
        os.symlink(sw / "model.safetensors", t / "model.safetensors")
        shutil.copy2(pre / "extension.json", t / "extension.json")
        c1 = run(SEG_CONFIGS["p7"], t, 85680, {"seg.root": str(seg_root)})[1]
    record("S4 control: swapped weights under the pre-swap record refused", not c1.ok, c1.detail[:110])
    c2 = run(SEG_CONFIGS["p7"], ben, 85680, {"seg.root": str(seg_root)})[1]
    record("S4 control: BEN's base under a map overlay refused", not c2.ok, c2.detail[:110])


def s5_ben(ben: Path, u2: Path):
    """S5: U's BEN base: its weights are U2 final's, bit for bit, and its record names U's extended base and U2's
    admission. Control: N6's BEN base differs."""
    doc = json.loads((ben / "continued.json").read_text())
    w = sha256(ben / "model.safetensors")
    u = sha256(u2 / "model.safetensors")
    adm = doc.get("admission") or {}
    ok = (w == u == doc["weights_sha256"] and doc["base"]["weights_sha256"].startswith("7fa42212")
          and int(doc["vocab_size"]) == 81296 and adm.get("all_pass") is True)
    record("S5 U's BEN base", ok, f"weights {w[:12]} = U2 final's {u[:12]}: {w == u}; base {doc['base']['weights_sha256'][:12]}; "
           f"vocab {doc['vocab_size']}; admission all_pass {adm.get('all_pass')}")
    n6 = sha256(Path("/data/enric/runs/pretrain/a4_ben/base/b10cltrxnct_n6_ckpt23680/model.safetensors"))
    record("S5 control: N6's BEN base is other weights", n6 != w, f"N6's {n6[:12]}")


def s6_record(sw: Path, pre: Path):
    """S6: the swapped base's extension.json: the pre-swap record plus the row_swap block, its weights hash the file's.
    Control: the pre-swap record's hash is not the swapped file's."""
    d, p = json.loads((sw / "extension.json").read_text()), json.loads((pre / "extension.json").read_text())
    rs = d.get("row_swap") or {}
    others = sorted(k for k in set(d) | set(p) if k not in ("weights_sha256", "row_swap") and d.get(k) != p.get(k))
    (lu, mp, n) = slots()
    w = sha256(sw / d["weights_file"])
    ok = (not others and d["weights_sha256"] == w and rs.get("pre_swap_weights_sha256") == p["weights_sha256"]
          and rs.get("lulc_slot") == list(lu) and rs.get("map_slot") == list(mp)
          and json.loads((sw / "extension_preswap.json").read_text()) == p)
    record("S6 the swapped base's record", ok, f"other fields equal: {not others} {others[:3]}; weights {w[:12]}; "
           f"pre-swap {rs.get('pre_swap_weights_sha256', '')[:12]}; slots {rs.get('lulc_slot')} <-> {rs.get('map_slot')}")
    record("S6 control: the pre-swap hash is not the swapped file's", p["weights_sha256"] != w, p["weights_sha256"][:12])


def cmd_check(a) -> int:
    import torch
    torch.manual_seed(0)
    only = set(a.only.split(",")) if a.only else None
    steps = [("S1", lambda: s1_rows(a.pre, a.swapped)),
             ("S6", lambda: s6_record(a.swapped, a.pre)),
             ("S5", lambda: s5_ben(a.ben, a.u2)),
             ("S4", lambda: s4_preflight(a.swapped, a.pre, a.ben, a.seg_root)),
             ("S3", lambda: s3_trainable(a.swapped, a.n6_map, a.pre, a.seg_root)),
             ("S2", lambda: s2_equiv(a.pre, a.swapped, a.seg_root)),
             ("S0", lambda: s0_scan(a.seg_root))]
    for name, f in steps:
        if only is None or name in only:
            f()
    ok = all(r["pass"] for r in RESULTS)
    doc = {"pass": ok, "n": len(RESULTS), "failed": [r["check"] for r in RESULTS if not r["pass"]], "results": RESULTS,
           "pre": str(a.pre), "swapped": str(a.swapped), "ben": str(a.ben), "u2": str(a.u2)}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{sum(r['pass'] for r in RESULTS)}/{len(RESULTS)} pass")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------------------- score
def cmd_score(a) -> int:
    """A2's step52_score.py, unchanged, with the frozen tokenizers' directory and the segmentation root re-rooted."""
    from eo.data import seg_dataset as SD
    from eo.maps import frozen
    if a.frozen_root:
        old, new = str(frozen.FROZEN), str(a.frozen_root)
        frozen.FROZEN = a.frozen_root
        _record = frozen.record

        def _rerooted(arm, _r=_record):
            rec = _r(arm)
            rec["loader_frozen"] = rec["loader_frozen"].replace(old, new)
            return rec
        frozen.record = _rerooted
    if a.seg_root:
        old_root = SD.ROOT
        SD.ROOT = a.seg_root
        d = list(SD.SegSpec.__init__.__defaults__)
        hits = [i for i, v in enumerate(d) if v == old_root]
        if len(hits) != 1:
            raise SystemExit(f"SegSpec's defaults hold {old_root} {len(hits)} times, not once")
        d[hits[0]] = a.seg_root
        SD.SegSpec.__init__.__defaults__ = tuple(d)
        if SD.SegSpec("pastis", "b4375_224").root != a.seg_root:
            raise SystemExit("SegSpec's root default did not move")
    if a.maps_root:
        from eo.maps import sets
        sets.ROOT = a.maps_root
        sets.MANIFEST = a.maps_root / "manifest.json"    # derived from ROOT at import (the scoring gate's first run, 13 Dec)
        if not sets.MANIFEST.is_file():
            raise SystemExit(f"no manifest under {a.maps_root}")
        for ent in sets.HELD_OUT.values():
            for k in ("labels", "ids"):
                ent[k] = str(a.maps_root / Path(ent[k]).name)
    path = REPO / "eo/experiments/segmentation/step52_score.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("step52_score", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.argv = ["step52_score.py"] + a.rest
    mod.main()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("swap")
    s.add_argument("--pre", required=True, type=Path)
    s.add_argument("--out", required=True, type=Path)
    c = sub.add_parser("check")
    c.add_argument("--pre", required=True, type=Path)
    c.add_argument("--swapped", required=True, type=Path)
    c.add_argument("--n6-map", required=True, type=Path)
    c.add_argument("--ben", required=True, type=Path)
    c.add_argument("--u2", required=True, type=Path, help="U2 final's checkpoint directory")
    c.add_argument("--seg-root", type=Path, default=SEG_ROOT)
    c.add_argument("--only", default=None)
    c.add_argument("--out", type=Path, default=None)
    k = sub.add_parser("score")
    k.add_argument("--frozen-root", type=Path, default=None)
    k.add_argument("--seg-root", type=Path, default=None)
    k.add_argument("--maps-root", type=Path, default=None, help="the val label sets (eo/maps/sets.py's ROOT, and "
                   "KuroSiwo's held-out files by name), each still checked by its SHA-256")
    k.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.cmd == "score" and a.rest and a.rest[0] == "--":
        a.rest = a.rest[1:]
    return {"swap": cmd_swap, "check": cmd_check, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
