#!/usr/bin/env python
"""Paper C, the consistency thread, Step 6, E6: A2's Route C, the U-Net head, on MM-5B's L3 (docs/plans/
paper_c_mm5b_accuracy.md, 6.10, where the design and the reading rule were written before any number).

    a2seg:  python consistency_step6_head.py labels                       # <5% root>/LABELS_L3 (CPU), gate H1
    .venv:  python consistency_step6_head.py gate [--only H2,H3,H4,H5]    # CPU
    .venv:  python consistency_step6_head.py predict --ckpt DIR --root DIR --out DIR [--precision bf16] [--limit N]
    .venv:  python consistency_step6_head.py read [--maps DIR]            # CPU; needs the predictions
    .venv:  python consistency_step6_head.py selftest                     # the read on planted maps (H6)

H1  The labels: the training crops' (k = 0) class pixels equal classes.json's 05/train/L3; every view of the training and
    selection roles, at its dihedral, has exactly the root's VOID_224 row (control: the next dihedral); no test crop.
H2  The examples: both copies are S''s own S2 block; positions 0..395; the crops and views of draw epochs 0, 1 and 7 are
    S''s (control: seed 43); every refusal, each beside a call that is accepted.
H3  The model: the features are the hidden states at 199..394, and the first copy's last token moves the second copy's first
    (control: it does not move the first copy's first); exactly the adapters and the head train.
H4  The config differs from S''s in exactly seg.route, seg.format, seg.eval_format, max_length and seg_head (control: a stray
    key).
H5  Two steps through pretrain.py on the CPU: every frozen tensor bit-identical, every adapter's B and head tensor moved,
    finite losses; the save loads back strictly and `predict` writes maps from it.
H6  (selftest) The read: the truth scores 1; S' s42's own vote gives S' s42's stored mIoU and E2's read of it exactly; the
    next crop's truth falls (control).
READ  L3: the head's argmax (the unlabelled class masked) against S''s P-dir vote (K = 8, seed mean; E2's TITAN V read), on
    the 3,389 test crops, mIoU paired on the read's scene resampling. L1, L2: the head's L3 through the tree against S''s
    P-derive. The control: the head on another crop's S2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (REPO, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ROOT5 = Path("/data/enric/data/mm5b_r5")
STEP6 = Path("/data/enric/reports/paper_c/consistency/step6")
OUT = Path(os.environ.get("STEP6_HEAD_OUT", str(STEP6 / "head")))
RFS = STEP6 / "readrfs"                                   # E2's read: S''s confusions, on the TITAN V's maps
CLASSES = STEP6 / "root" / "classes.json"
MAP_BASE = "/data/enric/runs/pretrain/a2_seg/base/b10cltrxnct_n6_ext_map_c_ckpt23680"
CFG, CFG_SP = "eo_seg/mm5b_s5_head", "eo_seg/mm5b_s5"
NAMES3 = ["paddy field", "other field", "forest", "natural meadow", "artificial meadow", "river", "lake", "pond",
          "factory/storage/commercial", "urban residential", "rural residential", "stadium", "park/square", "road",
          "overpass", "railway station", "airport", "bare land"]
RAREST = (12, 13, 15, 16, 17)                             # stadium, park/square, overpass, railway station, airport
RESULTS: dict = {}


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def record(name: str, ok: bool, detail) -> bool:
    RESULTS[name] = {"ok": bool(ok), "detail": detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return bool(ok)


def finish(path: Path) -> int:
    ok = bool(RESULTS) and all(r["ok"] for r in RESULTS.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"when": now(), "code_sha256": sha(Path(__file__).resolve()), "ok": ok,
                                "checks": RESULTS}, indent=1, default=str) + "\n")
    print(f"{'PASS' if ok else 'FAIL'}: {sum(r['ok'] for r in RESULTS.values())}/{len(RESULTS)} -> {path}", flush=True)
    return 0 if ok else 1


def refuses(f) -> str:
    try:
        f()
    except (ValueError, PermissionError, RuntimeError, TypeError) as e:
        return f"{type(e).__name__}: {str(e)[:90]}"
    return ""


# ------------------------------------------------------------------------------------------------------ labels (a2seg)
def cmd_labels(a) -> int:
    import pandas as pd

    import consistency_step6_root as R6
    import mm5b_root as MR
    tok = ROOT5 / "mm5b" / "tok"
    assert R6.TOK == tok, (R6.TOK, tok)
    v = pd.read_parquet(tok / "views.parquet")
    rows = v[v.split.isin(["train", "val"]) & (v.k == 0)].sort_values(["scene", "view"]).reset_index(drop=True)
    lab = MR.label_crops(rows, "L3", MR.Scenes())
    samples = rows.sample_idx.to_numpy(np.int64)
    test = set(v[v.split == "test"].sample_idx.tolist())
    tr = (rows.split == "train").to_numpy()
    want = np.asarray(json.loads(CLASSES.read_text())["counts"]["05/train/L3"][1:], np.int64)
    got = np.bincount(lab[tr].ravel(), minlength=19)[1:]
    record("H1 training pixels equal classes.json's", np.array_equal(got, want), f"{int(got.sum()):,} px")
    record("H1 control: one crop left out", not np.array_equal(np.bincount(lab[tr][1:].ravel(), minlength=19)[1:], want), "")
    roles = v[v.split.isin(["train", "val"])]
    record("H1 every crop once, none of the test role's",
           len(set(samples.tolist())) == len(samples) and set(samples.tolist()) == set(roles.sample_idx.tolist())
           and not set(samples.tolist()) & test, f"{int(tr.sum())} training and {int((~tr).sum())} selection crops")
    void = np.load(tok / "VOID_224" / "void.npy")
    at = {int(s): i for i, s in enumerate(samples)}
    bad = ctl = n = mixed = 0
    for k, g in roles.groupby("k"):
        idx = np.asarray([at[int(s)] for s in g.sample_idx])
        want_v = void[g.view.to_numpy()]
        for j in range(0, len(idx), 1024):
            x = lab[idx[j:j + 1024]]
            w = want_v[j:j + 1024]
            bad += int((R6.void_cells(MR.dihedral(x, int(k))) != w).any(1).sum())
            m = w.any(1) & ~w.all(1)
            mixed += int(m.sum())
            ctl += int((R6.void_cells(MR.dihedral(x[m], (int(k) + 1) % 8)) != w[m]).any(1).sum())
            n += len(x)
    record("H1 every view's void cells are the root's", bad == 0, f"{n} views, {bad} differ")
    record("H1 control: the next dihedral", ctl > 0.9 * mixed, f"{ctl} of {mixed} views with some void cells differ")
    rc = finish(OUT / "gate" / "H1.json")
    if rc:
        print("labels: a check failed; nothing written", file=sys.stderr)
        return rc
    d = tok / "LABELS_L3"
    if d.exists():                                           # never replaced: equal or refused
        same = np.array_equal(np.load(d / "labels.npy", mmap_mode="r"), lab) and np.array_equal(np.load(d / "samples.npy"), samples)
        print(f"{d} exists and is {'equal' if same else 'DIFFERENT'}: not replaced")
        return 0 if same else 1
    tmp = d.with_name("LABELS_L3.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    np.save(tmp / "labels.npy", lab)
    np.save(tmp / "samples.npy", samples)
    (tmp / "metadata.json").write_text(json.dumps({
        "task": "mm5b", "level": "L3", "k": 0, "roles": ["train", "val"], "n_crops": len(samples), "unlabelled": 0,
        "classes": NAMES3, "made_by": "eo/experiments/paper_c/consistency_step6_head.py labels",
        "code_sha256": sha(Path(__file__).resolve()), "when": now()}, indent=1) + "\n")
    tmp.rename(d)
    print(f"wrote {d}: {lab.shape}; " + ", ".join(f"{f.name} {sha(f)}" for f in sorted(d.iterdir())))
    return 0


# --------------------------------------------------------------------------------------------------------- gates (.venv)
def compose(name: str, overrides=()):
    from hydra import compose as C, initialize_config_dir
    with initialize_config_dir(config_dir=str(REPO / "conf/pretrain_vision"), version_base=None):
        return C(config_name=name, overrides=list(overrides))


def flat(d, pre="") -> dict:
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v})
    return out


def h2() -> None:
    from eo.data import mm5b_dataset as M, mm5b_head_dataset as MH, seg_dataset as SD
    root = [f"seg.root={ROOT5}", "seed=42"]
    cfg, cs = compose(CFG, root), compose(CFG_SP, root)
    ds, sp = SD.build(cfg, "train"), SD.build(cs, "train")
    dv, sv = SD.build(cfg, "eval"), SD.build(cs, "eval")
    s43 = SD.build(compose(CFG, [f"seg.root={ROOT5}", "seed=43"]), "train")
    same, other, n = True, False, 0
    for e in (0, 1, 7):
        a, b, c = ([d.view_at(i, e) for i in range(len(d))] for d in (ds, sp, s43))
        same &= a == b
        other |= a == c
        n += len(a)
    record("H2 S''s crops and views, epochs 0, 1 and 7", same and len(ds) == len(sp) == 10112, f"{n} draws, epoch {len(ds)}")
    record("H2 control: seed 43 draws others", not other, "")
    record("H2 the selection views are S''s", dv.views.view.tolist() == sv.views.view.tolist() and len(dv) == 1788, len(dv))
    ok, keys = True, set()
    for d in (ds, dv):
        for i in range(0, len(d), max(1, len(d) // 40)):
            it, v = d[i], d.view_at(i)
            s2 = sp._s2_chunk(int(sp.in_rows[v, 0]))
            keys |= set(it)
            ok &= (it["input_ids"][:198].equal(s2) and it["input_ids"][198:].equal(s2)
                   and it["position_ids"].tolist() == list(range(396)) and bool(it["attention_mask"].all())
                   and int((it["modality_ids"] > 0).sum()) == 392 and tuple(it["seg_labels"].shape) == (224, 224)
                   and int(it["seg_labels"].min()) >= 0 and int(it["seg_labels"].max()) <= 18)
    record("H2 the examples: S''s S2 block twice, labels 0..18", ok and keys == {
        "input_ids", "attention_mask", "position_ids", "modality_ids", "seg_labels"}, sorted(keys))
    v = int(ds.views.view.values[1])
    ds._k[v] = (ds._k[v] + 1) % 8
    void = np.asarray(ds.void[v])
    vs = [int(x) for x in ds.views.view.values[1::8][:200]]
    mixed = [x for x in vs if np.asarray(ds.void[x]).any() and not np.asarray(ds.void[x]).all()]
    keep = {x: ds._k[x] for x in mixed}
    for x in mixed:
        ds._k[x] = (keep[x] + 1) % 8
    hits = sum(bool(refuses(lambda x=x: ds.view_label(x))) for x in mixed)
    ds._k.update(keep)
    ds._k[v] = (ds._k[v] - 1) % 8 if v not in keep else keep[v]
    record("H2 a wrong dihedral is refused at serving", hits > 0.9 * len(mixed) and void is not None, f"{hits} of {len(mixed)}")
    mk = lambda **k: M.MM5BSpec(root=ROOT5, base_vocab=ds.spec.base_vocab, map_layout=ds.spec.map_layout, **k)
    no = {"format mix": lambda: MH.MM5BHeadDataset(mk(split="val", fmt="mix")),
          "max_length 792": lambda: MH.MM5BHeadDataset(mk(split="val", fmt="3"), max_length=792),
          "the test role": lambda: MH.MM5BHeadDataset(mk(split="test", fmt="3")),
          "the test role's labels": lambda: MH.MM5BHeadDataset(mk(split="test", fmt="3"), allow_test=True),
          "repeat rfs": lambda: SD.build(compose(CFG, root + ["+seg.repeat=rfs"]), "train"),
          "a root without labels": lambda: MH.MM5BHeadDataset(M.MM5BSpec(split="val", fmt="3", base_vocab=ds.spec.base_vocab,
                                                                        map_layout=ds.spec.map_layout)),
          "a map sequence": lambda: ds.sequence(v)}
    got = {k: refuses(f) for k, f in no.items()}
    good = not refuses(lambda: MH.MM5BHeadDataset(mk(split="val", fmt="3"), max_length=396)) \
        and not refuses(lambda: MH.MM5BHeadDataset(mk(split="test", fmt="3"), allow_test=True, labels=False))
    record("H2 refusals", all(got.values()) and good, got)


def h3() -> None:
    import torch

    from eo.data import seg_dataset as SD
    from eo.finetune.seg_head import build_head_model
    torch.manual_seed(0)
    m, cfg = build_head_model(CFG, None, device="cpu", overrides=[f"finetune.init_from={MAP_BASE}", f"seg.root={ROOT5}"])
    ds = SD.build(cfg, "eval")
    it = ds.head_item(int(ds.views.view.values[0]))
    ids, pos = it["input_ids"][None], it["position_ids"][None]
    info = ds.V.get_modality("S2L2A")
    ids2 = ids.clone()
    ids2[0, 196] = info.codebook_offset + (int(ids[0, 196]) - info.codebook_offset + 1) % info.codebook_size
    with torch.no_grad():
        h = lambda x: m.lm.model(input_ids=x, position_ids=pos, output_hidden_states=True, use_cache=False).hidden_states
        o1, o2, f = h(ids), h(ids2), m.features(ids, None, pos)
        out = m(ids, None, pos, it["seg_labels"][None])
    sees = [float((o1[i][0, 199] - o2[i][0, 199]).abs().max()) for i in m.layers]
    first = [float((o1[i][0, 1] - o2[i][0, 1]).abs().max()) for i in m.layers]
    record("H3 the head reads the second copy, which sees the whole crop",
           all(torch.equal(f[j], o1[i][:, 199:395]) for j, i in enumerate(m.layers)) and min(sees) > 1e-4, sees)
    record("H3 control: the first copy's first token does not move", max(first) == 0.0, first)
    record("H3 19 classes at 224 px, 0 ignored", (m.n_classes, m.ignore, m.native) == (19, 0, 224)
           and tuple(out.logits.shape) == (1, 19, 224, 224) and bool(torch.isfinite(out.loss)), f"loss {float(out.loss):.3f}")
    tr = [n for n, p in m.named_parameters() if p.requires_grad]
    record("H3 exactly the adapters and the head train", bool(tr) and all(n.startswith("head.") or "lora_" in n for n in tr)
           and any("lora_" in n for n in tr) and all(p.requires_grad for p in m.head.parameters()),
           f"{sum('lora_' in n for n in tr)} adapter and {sum(n.startswith('head.') for n in tr)} head tensors")


def h4() -> None:
    from omegaconf import OmegaConf
    fl = lambda c: flat(OmegaConf.to_container(c, resolve=False))
    a, b = fl(compose(CFG)), fl(compose(CFG_SP))
    diff = lambda x, y: {k for k in set(x) | set(y) if x.get(k, "<absent>") != y.get(k, "<absent>")}
    want = {"seg.route", "seg.format", "seg.eval_format", "max_length"} | {k for k in a if k.startswith("seg_head.")}
    d = diff(a, b)
    record("H4 the config is S''s but for the route's keys", d == want, sorted(d))
    c = fl(compose(CFG, ["weight_decay=0.123"]))
    record("H4 control: a stray key", diff(c, b) != want, "")
    record("H4 seg_head is A2's but for the head's LR", {k: v for k, v in a.items() if k.startswith("seg_head.")} == {
        **{k: v for k, v in fl(compose("eo_seg/s42_c_pastis", ["seg_head.lr=1.0e-3"])).items() if k.startswith("seg_head.")},
        "seg_head.loss": "ce"}, "")


def h5() -> None:
    import torch

    from eo.finetune.init import _load_state, _weights
    out = Path(os.environ.get("STEP6_HEAD_TMP", "/data/enric/tmp/e6_head/smoke"))
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    env = {**os.environ, "WANDB_MODE": "disabled", "TOKENIZERS_PARALLELISM": "false", "CUDA_VISIBLE_DEVICES": "",
           "HF_HUB_OFFLINE": "1", "HF_HOME": "/data/enric/hf", "MOR_SAVE_DIR": str(out), "TERRAMESH_TOK_ROOT": "/data/enric/data/TerraMesh/val"}
    r = subprocess.run([sys.executable, "pretrain.py", "--config-path", "conf/pretrain_vision", "--config-name", CFG,
                        "name=h5", f"output_dir={out}/h5", "wandb_run_name=h5", "wandb=false", "seed=42", f"seg.root={ROOT5}",
                        f"finetune.init_from={MAP_BASE}", "num_train_steps=2", "stop_steps=2", "num_warmup_steps=0",
                        "lr_scheduler_kwargs.num_decay_steps=0", "save_steps=2", "eval_on_start=false", "eval_steps=1000",
                        "total_batch_size=2", "per_device_train_batch_size=2", "logging_steps=1", "dataloader_num_workers=0",
                        "precision=fp32", "weight_decay=0.1", "plateau_stop.enable=false", f"hydra.run.dir={out}/hydra"],
                       cwd=REPO, env=env, capture_output=True, text=True)
    (out / "pretrain.log").write_text(r.stdout + r.stderr)
    cks = sorted(out.rglob("checkpoint-2"))
    if r.returncode or not cks:
        record("H5 two steps through pretrain.py", False, f"exit {r.returncode}; {out}/pretrain.log: {r.stderr[-400:]}")
        return
    st, base = _load_state(_weights(cks[0])), _load_state(_weights(Path(MAP_BASE)))

    def changed(state) -> tuple:
        n, out_ = 0, []
        for k, t in state.items():
            if k.startswith("lm.") and "lora_" not in k and "embed_tokens" not in k:
                kb = k[3:].replace(".base.", ".")
                if kb in base:
                    n += 1
                    if not torch.equal(t.float(), base[kb].float()):
                        out_.append(k)
        return n, out_
    frozen, bad = changed(st)
    kp = next(k for k in st if k.endswith("input_layernorm.weight"))
    planted = changed({**st, kp: st[kp] + 1e-3})[1]
    lb = [k for k in st if "lora_B" in k]
    moved = sum(bool(st[k].abs().max() > 0) for k in lb)
    emb = [k for k in st if "embed_tokens" in k]
    V = base["model.embed_tokens.weight"].float()
    rows = torch.cat([st[k].float() for k in sorted(emb, key=lambda k: ".new" in k)]) if len(emb) > 1 else st[emb[0]].float()
    emb_eq = rows.shape == V.shape and torch.equal(rows, V)
    hist = json.loads((cks[0] / "trainer_state.json").read_text())["log_history"]
    losses = [h["loss"] for h in hist if "loss" in h]
    record("H5 frozen tensors bit-identical, the map rows among them", not bad and frozen > 200 and emb_eq,
           f"{frozen} body tensors, {len(bad)} differ; the {rows.shape[0]} vocabulary rows equal: {emb_eq}")
    record("H5 every adapter moved", len(lb) > 100 and moved == len(lb), f"{moved} of {len(lb)} lora_B tensors")
    record("H5 finite losses", len(losses) == 2 and all(np.isfinite(losses)), losses)
    record("H5 control: a planted change to one frozen tensor is seen", planted == [kp], planted)
    p = argparse.Namespace(ckpt=str(cks[0]), root=str(ROOT5), out=str(out / "pred"), precision="fp32", limit=4, batch=4,
                           expect_gpu=None)
    rc = cmd_predict(p)
    maps = np.load(out / "pred" / "full_L3.npy")
    record("H5 predict loads the save strictly and writes maps", rc == 0 and maps.shape == (4, 224, 224)
           and maps.min() >= 1 and maps.max() <= 18, maps.shape)


def cmd_gate(a) -> int:
    todo = {"H2": h2, "H3": h3, "H4": h4, "H5": h5}
    only = a.only.split(",") if a.only else list(todo)
    for k in only:
        t0 = time.time()
        todo[k]()
        print(f"{k}: {time.time() - t0:.0f} s", flush=True)
    return finish(OUT / "gate" / f"{'_'.join(only)}.json")


# ---------------------------------------------------------------------------------------------------------- predict
def cmd_predict(a) -> int:
    import torch

    import consistency_step6_read as R
    from eo.data import mm5b_dataset as M, mm5b_head_dataset as MH
    from eo.finetune.seg_head import build_head_model
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    if a.expect_gpu and a.expect_gpu not in gpu:
        raise SystemExit(f"the card is {gpu!r}, not {a.expect_gpu!r}")
    if a.precision == "bf16" and "A100" not in gpu:
        raise SystemExit("bf16 runs on an A100 only")
    ck = Path(a.ckpt)
    m, cfg = build_head_model(CFG, str(ck), device=dev, overrides=[f"seg.root={a.root}"])
    from eo.data import map_vocab as MV
    lay = MV.for_total(int(cfg.model_config.vocab_size))
    ds = MH.MM5BHeadDataset(M.MM5BSpec(split="test", fmt="3", root=Path(a.root), base_vocab=lay.base_vocab,
                                       map_layout=lay.name), allow_test=True, labels=False)
    views = ds.views.sort_values("view").view.to_numpy(np.int64)       # consistency_step6_read.test_views's order
    if len(views) != 3389:
        raise SystemExit(f"{len(views)} test views, not 3,389")
    sig = R.derangement(len(views), 0)
    n = len(views) if not a.limit else int(a.limit)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = torch.autocast("cuda", dtype=torch.bfloat16) if a.precision == "bf16" else torch.autocast(dev, enabled=False)
    t0 = time.time()
    for name in ("full", "wrong"):
        maps = np.zeros((n, 224, 224), np.uint8)
        for s in range(0, n, a.batch):
            idx = range(s, min(s + a.batch, n))
            its = [ds.head_input(int(views[i]), None if name == "full" else int(views[sig[i]])) for i in idx]
            b = {k: torch.stack([it[k] for it in its]).to(dev) for k in ("input_ids", "attention_mask", "position_ids")}
            with torch.no_grad(), ctx:
                nat = m.pooled_logits(b["input_ids"], b["attention_mask"], b["position_ids"]).float()
            if not bool(torch.isfinite(nat).all()):
                raise SystemExit(f"{name}: non-finite logits at crop {s}")
            nat[:, m.ignore] = -torch.inf
            maps[s:s + len(its)] = nat.argmax(1).to(torch.uint8).cpu().numpy()
        np.save(out / f"{name}_L3.npy", maps)
        print(f"predict {name}: {n} crops, {time.time() - t0:.0f} s", flush=True)
    w = next(p for p in (ck / "model.safetensors", ck / "pytorch_model.bin") if p.exists())
    (out / "metadata.json").write_text(json.dumps({
        "when": now(), "ckpt": str(ck), "weights_sha256": sha(w), "gpu": gpu, "precision": a.precision, "n": n,
        "batch": a.batch, "views_sha256": hashlib.sha256(views.tobytes()).hexdigest(), "seconds": time.time() - t0,
        "code_sha256": sha(Path(__file__).resolve()),
        "maps_sha256": {k: sha(out / f"{k}_L3.npy") for k in ("full", "wrong")}}, indent=1) + "\n")
    return 0


# ------------------------------------------------------------------------------------------------------------- read
def scene_cms(pred: np.ndarray, truth, scene: np.ndarray, S: int) -> dict:
    """Per-scene confusions (rows the truth, labelled pixels only) of an L3 map and of its parents."""
    import consistency_step6_read as R
    par = {3: np.arange(19, dtype=np.uint8), 2: R.P2, 1: R.P1}
    out = {lv: np.zeros((S, R.NCLS[lv], R.NCLS[lv]), np.int64) for lv in (1, 2, 3)}
    for i in range(len(pred)):
        t = np.asarray(truth[i])
        L = t > 0
        t3, p3 = t[L].astype(np.int64), np.asarray(pred[i])[L]
        if p3.size and (p3.min() < 1 or p3.max() > 18):
            raise ValueError(f"crop {i}: a prediction outside 1..18")
        for lv, n in R.NCLS.items():
            out[lv][scene[i]] += np.bincount((par[lv][t3].astype(np.int64) - 1) * n + par[lv][p3] - 1,
                                             minlength=n * n).reshape(n, n)
    return out


def setup():
    import consistency_step6_read as R
    v = R.test_views()
    scene, names = R.scene_index(v, np.arange(len(v)))
    truth = np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r")
    z = np.load(RFS / "read_cms.npz")
    j = json.loads((RFS / "read.json").read_text())
    if not j["controls_ok"] or list(j["scene_order"]) != list(names):
        raise SystemExit("E2's read is not usable: its controls or its scene order")
    return R, v, scene, len(names), truth, z, j


def compare(cms: dict, z, R) -> dict:
    """The head against S' (seed mean): L3 against P-dir, L1 and L2 against P-derive; paired on one resampling."""
    S = cms[3].shape[0]
    W = R.boot_weights(S)
    out = {}
    for lv in (1, 2, 3):
        name = "dir" if lv == 3 else "derive"
        p, r = R.miou_stat(cms[lv], W)
        sp = [R.miou_stat(z[f"s5_{s}__{name}_{lv}"], W) for s in (42, 43)]
        q, rq = float(np.mean([x[0] for x in sp])), np.mean([x[1] for x in sp], 0)
        out[f"L{lv}"] = {"against": f"P-{name}", "head": 100 * p, "head_ci": [100 * x for x in R.interval(r)],
                         "sprime": 100 * q, "sprime_seeds": [100 * x[0] for x in sp], "delta": 100 * (p - q),
                         "delta_ci": [100 * x for x in R.interval(r - rq)]}
    return out


def verdict(d: float, ci) -> str:
    """6.10's reading, fixed before any number."""
    if min(abs(d - 5), abs(d - 2)) <= 1.0:
        return "unclear: within a point of a threshold, on one seed"
    if d >= 5 and ci[0] > 0:
        return "the decoder can hold the classes and writing the map loses them: E5 first, then RL"
    if d < 2:
        return "the representation or the data limits both: the 360M base first, then the wider context"
    return "between: both contribute; 6.9's order stands"


def cmd_selftest(a) -> int:
    R, v, scene, S, truth, z, j = setup()
    n = 400
    sub = np.linspace(0, len(v) - 1, n).astype(int)
    c = scene_cms(np.where(truth[sub] > 0, truth[sub], 1), truth[sub], scene[sub], S)
    record("H6 the truth scores 1", all(abs(R.miou(c[lv].sum(0)) - 1) < 1e-12 for lv in (1, 2, 3)), n)
    t2 = np.load(R.OUT / "labels" / "truth_L2.npy", mmap_mode="r")[sub]
    t1 = np.load(R.OUT / "labels" / "truth_L1.npy", mmap_mode="r")[sub]
    record("H6 the tree gives the release's L1 and L2", np.array_equal(R.P2[truth[sub]], t2) and np.array_equal(R.P1[truth[sub]], t1), "")
    nxt = np.roll(truth[sub], 1, 0)
    c = scene_cms(np.where(nxt > 0, nxt, 1), truth[sub], scene[sub], S)
    record("H6 control: the next crop's truth", R.miou(c[3].sum(0)) < 0.5, f"{100 * R.miou(c[3].sum(0)):.1f}")
    x = np.load(RFS / "maps" / "s5_42" / "dir3_L3.npy", mmap_mode="r")
    pred = np.stack([R.vote(np.asarray(x[i]), 18) for i in range(len(v))])
    c = scene_cms(pred, truth, scene, S)
    eq = {lv: bool(np.array_equal(c[lv], z[f"s5_42__{'dir' if lv == 3 else 'derive'}_{lv}"])) for lv in (3,)}
    r = compare(c, z, R)
    record("H6 S' s42's own vote reproduces E2's per-scene confusions at L3", all(eq.values()), eq)
    want = 100 * (float(R.miou(z["s5_42__dir_3"].sum(0))) - float(np.mean([R.miou(z[f"s5_{s}__dir_3"].sum(0)) for s in (42, 43)])))
    record("H6 and its delta is s42 minus the seed mean", abs(r["L3"]["delta"] - want) < 1e-9, f"{want:+.3f}")
    c = scene_cms(np.roll(pred, 1, 0), truth, scene, S)
    record("H6 control: the votes one crop over differ", not np.array_equal(c[3], z["s5_42__dir_3"]), "")
    record("H6 the reading rule", [verdict(*x)[:7] for x in ((9, (7, 11)), (0, (-1, 1)), (3.5, (2, 5)), (5.5, (4, 7)), (9, (-1, 11)))]
           == ["the dec", "the rep", "between", "unclear", "between"], "five planted cases")
    return finish(OUT / "gate" / "H6.json")


def cmd_read(a) -> int:
    R, v, scene, S, truth, z, j = setup()
    g = OUT / "gate" / "H6.json"
    me = sha(Path(__file__).resolve())
    if not g.exists() or not json.loads(g.read_text())["ok"] or json.loads(g.read_text())["code_sha256"] != me:
        raise SystemExit("H6 has not passed on this file")
    d = Path(a.maps) if a.maps else OUT / "maps"
    meta = json.loads((d / "metadata.json").read_text())
    if meta["n"] != len(v) or meta["views_sha256"] != hashlib.sha256(v.view.to_numpy(np.int64).tobytes()).hexdigest():
        raise SystemExit(f"{d}: not the {len(v)} test crops in the read's order")
    for k, h in meta["maps_sha256"].items():
        if sha(d / f"{k}_L3.npy") != h:
            raise SystemExit(f"{d}/{k}_L3.npy differs from its record")
    cm = {k: scene_cms(np.load(d / f"{k}_L3.npy", mmap_mode="r"), truth, scene, S) for k in ("full", "wrong")}
    res = compare(cm["full"], z, R)
    wrong = compare(cm["wrong"], z, R)
    W = R.boot_weights(S)
    iou = lambda c: (np.diagonal(c, axis1=-2, axis2=-1) / np.maximum(c.sum(-1) + c.sum(-2) - np.diagonal(c, axis1=-2, axis2=-1), 1))
    rep = lambda c: iou(np.einsum("bs,sij->bij", W, c.astype(np.float64)))
    sc = {s: z[f"s5_{s}__dir_3"] for s in (42, 43)}
    dc = 100 * (rep(cm["full"][3]) - (rep(sc[42]) + rep(sc[43])) / 2)
    h, s = 100 * iou(cm["full"][3].sum(0)), 50 * (iou(sc[42].sum(0)) + iou(sc[43].sum(0)))
    P = cm["full"][3].sum(0)
    rows = [{"class": NAMES3[i], "head": h[i], "sprime": s[i], "delta": h[i] - s[i],
             "ci": np.percentile(dc[:, i], [2.5, 97.5]).tolist(), "head_recall": 100 * P[i, i] / max(P[i].sum(), 1),
             "head_written_over_true": P[:, i].sum() / max(P[i].sum(), 1), "rarest": i + 1 in RAREST} for i in range(18)]
    ctl = wrong["L3"]["head"] < 0.5 * res["L3"]["head"]
    r = {"when": now(), "code_sha256": me, "maps": meta, "read": res, "wrong_input": wrong["L3"]["head"], "controls_ok": bool(ctl),
         "classes": rows, "rarest_mean": {"head": float(np.mean([x["head"] for x in rows if x["rarest"]])),
                                         "sprime": float(np.mean([x["sprime"] for x in rows if x["rarest"]]))},
         "reading": verdict(res["L3"]["delta"], res["L3"]["delta_ci"]) if ctl else "invalid: the wrong-input control failed"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "read.json").write_text(json.dumps(r, indent=1) + "\n")
    np.savez(OUT / "read_cms.npz", **{f"{k}_{lv}": c[lv] for k, c in cm.items() for lv in (1, 2, 3)})
    f = lambda c: f"[{c[0]:+.2f}, {c[1]:+.2f}]"
    md = ["# E6: the U-Net head (Route C) on MM-5B against S'", "", f"{r['when']}, code {me[:8]}, controls ok: {ctl}", "",
          "| level | the head (one pass) | S' (K = 8, seed mean) | difference |", "|---|---|---|---|"]
    md += [f"| {k} (against {x['against']}) | {x['head']:.2f} | {x['sprime']:.2f} | {x['delta']:+.2f} {f(x['delta_ci'])} |" for k, x in res.items()]
    md += ["", f"Another crop's S2: {r['wrong_input']:.2f} at L3.", "", f"**Reading (6.10): {r['reading']}.**", "",
           "| L3 class | head | S' | difference | head recall | written / true |", "|---|---|---|---|---|---|"]
    md += [f"| {x['class']}{' *' if x['rarest'] else ''} | {x['head']:.1f} | {x['sprime']:.1f} | {x['delta']:+.1f} {f(x['ci'])} | "
           f"{x['head_recall']:.1f} | {x['head_written_over_true']:.2f} |" for x in rows]
    md += ["", f"\\* the five rarest: mean {r['rarest_mean']['head']:.2f} against {r['rarest_mean']['sprime']:.2f}."]
    (OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if ctl else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("labels")
    g = sub.add_parser("gate")
    g.add_argument("--only")
    p = sub.add_parser("predict")
    for k in ("ckpt", "root", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--precision", default="bf16", choices=("bf16", "fp32"))
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--expect-gpu")
    r = sub.add_parser("read")
    r.add_argument("--maps")
    sub.add_parser("selftest")
    a = ap.parse_args()
    return {"labels": cmd_labels, "gate": cmd_gate, "predict": cmd_predict, "read": cmd_read, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
