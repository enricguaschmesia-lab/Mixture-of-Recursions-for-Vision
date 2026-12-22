#!/usr/bin/env python
"""Paper C, consistency thread, Step 6 (MM-5B's accuracy), 6.12, E7: a U-Net on MM-5B's S2 crops before (arm P, pixels) and
after (arm T) our S2L2A tokenizer, read against E6's head and S' at L3 (docs/plans/paper_c_mm5b_accuracy.md, 6.12).

`mor` env (terratorch, segmentation_models_pytorch), but for `read` (.venv, as consistency_step6_head.py's):
    cache                       CPU  arm P's crops: the tokenizer's own standardized input, k = 0, the ten real bands
    gate                        CPU  J1-J4 below
    steps   --expect-gpu        GPU  J5 (the crops re-encode to the stored tokens) and the rule's choice of 10 or 50 steps
    decode  --expect-gpu        GPU  arm T's crops from the stored tokens, clamp off; resumable
    train   --arm P|T --expect-gpu   resumable at each epoch
    predict --arm P|T --expect-gpu   the 3,389 test crops, and the control on another crop's image
    read    [--arms P,T]        CPU  J6 (E6's own maps give E6's number), then the rule's differences and reading

ONE CROP SET, S''s and E6's: the 5% root's crops at k = 0, rows in view order. Training item i of epoch e is E6's own
(MM5BHeadDataset.view_at): a crop and one of its 8 orientations; the image is turned by the same dihedral as its label.
Only the image differs between the arms: the views, the initial weights and every setting are the same (J4 checks it).

GATES, each with a control that must fail
J1  the cached crop, turned by k, equals the tokenizer's input of view k (control: k + 1; another crop)
J2  the roles: no test crop among the training or selection rows (control: one planted)
J3  the views of epoch 0-2 are E6's, by its dataset (control: seed 43)
J4  the arms start from the same weights and see the same views (control: another init seed)
J5  the crops re-encode to the stored tokens, at least 99.9% equal (control: the next crop's tokens)
J6  E6's maps give E6's stored read exactly (control: the maps one crop over)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "eo"), str(Path(__file__).resolve().parent)]
ROOT5 = Path("/data/enric/data/mm5b_r5")
TOK = ROOT5 / "mm5b" / "tok"
OUT = Path(os.environ.get("STEP6_PIX_OUT", "/data/enric/reports/paper_c/consistency/step6/pix"))
CACHE = OUT / "cache"
E6 = Path("/data/enric/reports/paper_c/consistency/step6/head")
E6_MAPS = Path("/data/enric/runs/pretrain/a2_seg/mm5bhead_s42_20261222_2221/maps")
SEED, BATCH, E, EPOCHS, WARM, DECAY = 42, 32, 316, 50, 316, 3160
PATIENCE, REL, DECAY_FRAC, MIN_DECAY = 3, 1e-3, 0.25, 2            # E6's plateau stop (eo_seg/mm5b_s5)
LR_DEC, LR_ENC, WD, CLIP = 1e-3, 1e-4, 0.01, 1.0
N_CLASSES, IGNORE, NB = 19, 0, 10
TEN = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
STEPS_TOL, MARGIN = 0.02, 3.0
now = lambda: time.strftime("%Y-%m-%d %H:%M:%S %Z")


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def put(p: Path, d: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(d, indent=1) + "\n")
    os.replace(t, p)


def crops():
    """The 5% root's crops at k = 0 in view order, with their row in the caches."""
    import pandas as pd
    v = pd.read_parquet(TOK / "views.parquet")
    c = v[v.k == 0].sort_values("view").reset_index(drop=True)
    assert c.split.value_counts().to_dict() == {"train": 10116, "test": 3389, "val": 1788}, c.split.value_counts()
    c["row"] = np.arange(len(c))
    return v, c


def ten_index() -> list:
    """The ten real bands' places in the tokenizer's 12 (B01 and B09 are filled from them, so they add nothing)."""
    from eo.geobench import s2 as G
    b = list(G.ORDER)
    assert len(b) == 12 and tuple(TEN) == tuple(G.PASTIS_BANDS)
    return [b.index(x) for x in TEN]


def card(expect: str) -> str:
    import torch
    n = torch.cuda.get_device_name(0)
    if torch.cuda.device_count() != 1 or expect not in n:
        raise SystemExit(f"the card is {n!r} ({torch.cuda.device_count()} visible), not one {expect!r}")
    return n


def e6_dataset(split: str, seed: int = SEED, labels: bool = True):
    from eo.data import map_vocab as MV, mm5b_dataset as M, mm5b_head_dataset as MH
    lay = MV.for_total(85680)
    return MH.MM5BHeadDataset(M.MM5BSpec(split=split, fmt="3", root=ROOT5, base_vocab=lay.base_vocab, map_layout=lay.name),
                              seed=seed, batch=BATCH if split == "train" else 1, void="ignored" if labels else "kept",
                              allow_test=split == "test", labels=labels)


# --------------------------------------------------------------------------------------------------- the images
def cmd_cache(a) -> int:
    import mm5b_root as MR
    _, c = crops()
    ix = ten_index()
    f = CACHE / "P.npy"
    CACHE.mkdir(parents=True, exist_ok=True)
    t = CACHE / "P.part.npy"
    x = np.lib.format.open_memmap(t, mode="w+", dtype=np.float16, shape=(len(c), NB, 224, 224))
    sc, t0 = MR.Scenes(), time.time()
    for _, g in c.groupby("scene", sort=False):
        for i in range(0, len(g), 32):
            ch = g.iloc[i:i + 32]
            raw, sub = MR.raw_crops(ch, sc)
            x[ch.row.values] = MR.encoder_input(raw, sub, "cpu")[:, ix].numpy().astype(np.float16)
        print(f"  {g.row.max() + 1}/{len(c)}  {time.time() - t0:.0f} s", flush=True)
    x.flush()
    if not np.isfinite(np.asarray(x[::50])).all():
        raise SystemExit("non-finite pixels in the cache")
    os.replace(t, f)
    stats("P", c)
    return 0


def stats(arm: str, c) -> dict:
    """Per band mean and spread over the arm's TRAINING crops; the arm's record."""
    x = np.load(CACHE / f"{arm}.npy", mmap_mode="r")
    s = q = 0.0
    n = 0
    tr = c.row[c.split == "train"].values
    for i in range(0, len(tr), 64):
        b = np.asarray(x[tr[i:i + 64]], np.float64)
        s, q, n = s + b.sum((0, 2, 3)), q + (b ** 2).sum((0, 2, 3)), n + b.shape[0] * 224 * 224
    m = s / n
    r = {"arm": arm, "when": now(), "mean": m.tolist(), "std": np.sqrt(q / n - m ** 2).tolist(), "bands": TEN,
         "train_crops": len(tr), "code_sha256": sha(__file__)}
    put(CACHE / f"{arm}_stats.json", r)
    print(arm, "mean", np.round(m, 3), "std", np.round(r["std"], 3), flush=True)
    return r


def tokenizer():
    import torch
    from terramesh_tok import tokenizers as T
    sys.path.insert(0, str(REPO / "eo" / "experiments" / "tokenizer_contract"))
    import clamp_test as CT
    tok = T.build("S2L2A", "cuda")
    torch.set_float32_matmul_precision("highest")
    return tok, CT.scheduler_like(tok, **CT.VARIANTS["noclip"])


def decode_batch(tok, sched, codes: np.ndarray, index: int, steps: int) -> np.ndarray:
    """(32, 10, 224, 224) float16: one batch of 14 x 14 grids, padded to 32 with its first row, seeded by its index."""
    import torch
    n = len(codes)
    if n < BATCH:
        codes = np.concatenate([codes, np.repeat(codes[:1], BATCH - n, 0)])
    torch.manual_seed(index)
    torch.cuda.manual_seed_all(index)
    with torch.no_grad():
        o = tok.decode_tokens(torch.from_numpy(codes.astype(np.int64)).cuda().view(BATCH, 14, 14), timesteps=steps, scheduler=sched)
    o = o.float()[:n, ten_index()].cpu().numpy()
    if not np.isfinite(o).all():
        raise SystemExit(f"batch {index}: non-finite pixels")
    return o.astype(np.float16)


def cmd_steps(a) -> int:
    """J5, and the rule's choice: 10 steps if their error on 64 training crops is within 2% of 50 steps'."""
    import mm5b_root as MR
    sys.path.insert(0, str(REPO / "eo" / "scripts"))
    from tokenize_geobench import encode_fixed
    gpu = card(a.expect_gpu)
    _, c = crops()
    tr = c[c.split == "train"]
    pick = tr.iloc[np.sort(np.random.default_rng(0).choice(len(tr), 64, replace=False))]
    codes = np.load(TOK / "S2L2A_tok224" / "tokens.npy", mmap_mode="r")
    tok, sched = tokenizer()
    raw, sub = MR.raw_crops(pick, MR.Scenes())
    got = encode_fixed(tok, MR.encoder_input(raw, sub, "cuda"))
    want = np.asarray(codes[pick.view.values]).astype(np.int64)
    eq, ctl = float((got == want).mean()), float((got == np.roll(want, 1, 0)).mean())
    P = np.load(CACHE / "P.npy", mmap_mode="r")[pick.row.values].astype(np.float32)
    err, sec = {}, {}
    for s in (10, 50):
        t0 = time.time()
        d = np.concatenate([decode_batch(tok, sched, want[i:i + BATCH], i // BATCH, s) for i in (0, BATCH)]).astype(np.float32)
        sec[s] = (time.time() - t0) / 64
        err[s] = float(np.sqrt(((d - P) ** 2).mean((1, 2, 3))).mean())
        err[f"next_{s}"] = float(np.sqrt(((d - np.roll(P, 1, 0)) ** 2).mean((1, 2, 3))).mean())
    steps = 10 if err[10] <= (1 + STEPS_TOL) * err[50] else 50
    ok = eq >= 0.999 and ctl < 0.5 and all(err[s] < err[f"next_{s}"] for s in (10, 50))
    r = {"when": now(), "gpu": gpu, "ok": bool(ok), "tokens_equal": eq, "ctrl_next_crop_equal": ctl, "rmse_z": err,
         "seconds_per_crop": sec, "steps": steps, "rows": pick.row.tolist(), "code_sha256": sha(__file__)}
    put(OUT / "steps.json", r)
    print(json.dumps({k: v for k, v in r.items() if k != "rows"}), flush=True)
    return 0 if ok else 1


def cmd_decode(a) -> int:
    gpu = card(a.expect_gpu)
    st = json.loads((OUT / "steps.json").read_text())
    if not st["ok"]:
        raise SystemExit("J5 has not passed")
    _, c = crops()
    codes = np.asarray(np.load(TOK / "S2L2A_tok224" / "tokens.npy", mmap_mode="r")[c.view.values])
    part, done_f = CACHE / "T.part.npy", CACHE / "T_done.json"
    nb = math.ceil(len(c) / BATCH)
    done = json.loads(done_f.read_text()) if done_f.exists() and part.exists() else {"batches": 0, "steps": st["steps"], "gpu": gpu}
    if done["steps"] != st["steps"] or done["gpu"] != gpu:
        raise SystemExit("the partial decode used other settings")
    x = np.lib.format.open_memmap(part, mode="r+" if done["batches"] else "w+", dtype=np.float16, shape=(len(c), NB, 224, 224))
    tok, sched = tokenizer()
    t0, b0 = time.time(), done["batches"]
    for b in range(b0, nb):
        s = slice(b * BATCH, min((b + 1) * BATCH, len(c)))
        x[s] = decode_batch(tok, sched, codes[s], b, st["steps"])
        if b % 10 == 9 or b == nb - 1:
            x.flush()
            done["batches"] = b + 1
            put(done_f, done)
            print(f"  {b + 1}/{nb} batches, {(time.time() - t0) / (b + 1 - b0) / BATCH:.3f} s a crop", flush=True)
    del x
    os.replace(part, CACHE / "T.npy")
    stats("T", c)
    T, P = np.load(CACHE / "T.npy", mmap_mode="r"), np.load(CACHE / "P.npy", mmap_mode="r")
    r = c.row.values[::40]
    e = lambda q: float(np.sqrt(((T[r].astype(np.float32) - P[q].astype(np.float32)) ** 2).mean((1, 2, 3))).mean())
    own, nxt = e(r), e(np.roll(r, 1))
    print(f"decoded against pixels: RMSE {own:.3f}; against another crop's {nxt:.3f}", flush=True)
    put(CACHE / "T_check.json", {"rmse_z": own, "another_crop": nxt, "ok": own < nxt})
    return 0 if own < nxt else 1


# ----------------------------------------------------------------------------------------------------- the U-Net
def build_net(seed: int = SEED):
    import segmentation_models_pytorch as smp
    import torch
    torch.manual_seed(seed)
    return smp.Unet("resnet50", encoder_weights="imagenet", in_channels=NB, classes=N_CLASSES)


def net_hash(m) -> str:
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode())
        h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()


class Views:
    """Map-style: (the arm's image turned as the label, the label) for a list of views."""

    def __init__(self, arm: str, ds, views, row_of, k_of):
        self.arm, self.ds, self.views, self.row_of, self.k_of, self.x = arm, ds, views, row_of, k_of, None

    def __len__(self):
        return len(self.views)

    def __getitem__(self, i):
        import torch
        from eo.geobench.s2 import dihedral
        if self.x is None:
            self.x = np.load(CACHE / f"{self.arm}.npy", mmap_mode="r")
        v = int(self.views[i])
        img = dihedral(np.asarray(self.x[self.row_of[v]]), self.k_of[v])
        return torch.from_numpy(np.array(img)), torch.from_numpy(self.ds.view_label(v).astype(np.int64))


def maps_of(v, c):
    """view -> cache row (its crop's k = 0 row) and view -> k."""
    key = {(s, y, x): r for s, y, x, r in zip(c.scene, c.y0, c.x0, c.row)}
    return {w: key[(s, y, x)] for w, s, y, x in zip(v.view, v.scene, v.y0, v.x0)}, dict(zip(v.view.tolist(), v.k.tolist()))


def lr_factor(step: int, fired) -> float:
    """E6's schedule: one epoch of warm-up, then 1; a linear decay to 0 from the plateau's step, or over the last 3,160."""
    if step < WARM:
        return step / WARM
    t0, d = (fired["step"], fired["decay_steps"]) if fired else (EPOCHS * E - DECAY, DECAY)
    return 1.0 if step < t0 else max(0.0, (t0 + d - step) / d)


TM_LOG = Path("/data/enric/logs/paper_c/tm3b2_queue.log")             # TerraMind's test, which goes first on the shared disk
LEDGER = Path("/data/enric/reports/paper_c/gpu_ledger.md")


def yields(log: str, ledger: str, start: float, t: float) -> bool:
    """Whether to pause for TerraMind's decoding: over 20 min since its last decoded unit (or since our start, if later),
    32 if another session's unit took the GTX Titan X in between. Never once its queue has ended, stopped or has all 32."""
    ts = lambda s, f: time.mktime(time.strptime(s, f))
    lines = log.splitlines()[1:]                                                 # the first line is an old test's
    if any("QUEUE DONE" in x or "] STOP" in x for x in lines):
        return False
    dec = [x for x in lines if "] dec_" in x and x.rstrip().endswith(" done")]
    if len({x.split("] ")[1] for x in dec}) >= 32:
        return False
    ref = max([start] + [ts(x[1:20], "%Y-%m-%d %H:%M:%S") for x in dec])
    other = any(len(c) >= 5 and c[0] >= time.strftime("%Y-%m-%d %H:%M", time.localtime(ref)) and "mor" in c[1].lower()
                and "Titan X" in c[3] and c[4].startswith("start")
                for c in ([y.strip() for y in x.split("|")] for x in ledger.splitlines()[-200:]))
    return t - ref > 60 * (32 if other else 20)


def give_way(start: float, cap: float = 1800.0) -> None:
    """Between epochs: wait while `yields`, at most `cap` s before one more epoch (if a pause that long has not helped, we
    are not the cause). OUT/paused is touched while waiting, so that the queue's watchdog leaves the idle card alone."""
    t0, flag = time.time(), OUT / "paused"
    try:
        while time.time() - t0 < cap and yields(TM_LOG.read_text(), LEDGER.read_text(), start, time.time()):
            if not flag.exists():
                print(f"[{now()}] paused for TerraMind's decoding", flush=True)
            flag.touch()
            time.sleep(15)
    except (OSError, ValueError) as err:
        print(f"give_way: {err!r}; carrying on", flush=True)
    if flag.exists():
        flag.unlink()
        print(f"[{now()}] going on after {time.time() - t0:.0f} s", flush=True)


def cmd_train(a) -> int:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from eo.train.plateau_stop import decay_epochs, fires
    cpu = a.smoke == "cpu"
    gpu = "cpu" if cpu else card(a.expect_gpu)
    dev = "cpu" if cpu else "cuda"
    rd = OUT / (f"smoke_{a.arm}" if a.smoke else f"run_{a.arm}")
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "done.json").exists():
        print("done already")
        return 0
    v, c = crops()
    row_of, k_of = maps_of(v, c)
    tr, va = e6_dataset("train"), e6_dataset("val")
    st = json.loads((CACHE / f"{a.arm}_stats.json").read_text())
    mu, sd = (torch.tensor(st[k], dtype=torch.float32, device=dev).view(1, -1, 1, 1) for k in ("mean", "std"))
    m = build_net().to(dev)
    init = net_hash(m)
    enc = [p for n, p in m.named_parameters() if n.startswith("encoder.")]
    dec = [p for n, p in m.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": dec, "lr": LR_DEC, "base": LR_DEC}, {"params": enc, "lr": LR_ENC, "base": LR_ENC}], weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda", enabled=not cpu)
    S = {"epoch": 0, "hist": {}, "train_loss": {}, "fired": None, "best": None, "skipped": 0, "max_grad": 0.0, "views": {}}
    ck = rd / "last.pt"
    if ck.exists():
        z = torch.load(ck, map_location=dev, weights_only=False)
        if z["init"] != init or z["code"] != sha(__file__):
            raise SystemExit("last.pt is another init's or another version's")
        m.load_state_dict(z["model"]), opt.load_state_dict(z["opt"]), scaler.load_state_dict(z["scaler"])
        S = z["S"]
        print(f"resumed after epoch {S['epoch']}", flush=True)
    nw, began = 0 if cpu else 2, time.time()
    val_views = np.sort(va.views.view.to_numpy())
    n_ep, n_steps = (2, 3) if a.smoke else (EPOCHS, E)
    if a.smoke:
        val_views = val_views[:8]
    amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=not cpu)
    bs = 4 if cpu else BATCH

    def evaluate() -> float:
        m.eval()
        s = n = 0.0
        with torch.no_grad():
            for x, y in DataLoader(Views(a.arm, va, val_views, row_of, k_of), batch_size=bs, num_workers=nw):
                x, y = (x.to(dev).float() - mu) / sd, y.to(dev)
                with amp():
                    o = m(x)
                s += float(F.cross_entropy(o.float(), y, ignore_index=IGNORE, reduction="sum"))
                n += int((y != IGNORE).sum())
        return s / n

    while S["epoch"] < n_ep and not (S["fired"] and S["epoch"] * E >= S["fired"]["stop_step"]):
        if not a.smoke:
            give_way(began)
        e, t0 = S["epoch"], time.time()
        views = np.asarray([tr.view_at(i, e) for i in range(E * BATCH)])
        S["views"][e] = hashlib.sha256(views.astype(np.int64).tobytes()).hexdigest()
        m.train()
        tot = 0.0
        for j, (x, y) in enumerate(DataLoader(Views(a.arm, tr, views, row_of, k_of), batch_size=bs, num_workers=nw, drop_last=True, pin_memory=not cpu)):
            if j == n_steps:
                break
            f = lr_factor(e * E + j + (WARM if a.smoke else 0), S["fired"])
            for g in opt.param_groups:
                g["lr"] = g["base"] * f
            x, y = (x.to(dev, non_blocking=True).float() - mu) / sd, y.to(dev, non_blocking=True)
            with amp():
                o = m(x)
            loss = F.cross_entropy(o.float(), y, ignore_index=IGNORE)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), CLIP))
            scaler.step(opt)
            scaler.update()
            S["skipped"] += int(not math.isfinite(gn))
            S["max_grad"] = max(S["max_grad"], gn if math.isfinite(gn) else 0.0)
            tot += float(loss.detach())
            if not math.isfinite(tot):
                raise SystemExit(f"non-finite loss at epoch {e} step {j}")
            if a.smoke:
                print(f"  step {j} loss {float(loss.detach()):.4f} grad {gn:.2f}", flush=True)
        ce = evaluate()
        S["epoch"] = ep = e + 1
        S["hist"][ep], S["train_loss"][ep] = ce, tot / n_steps
        if S["best"] is None or ce < S["best"]["ce"]:
            S["best"] = {"epoch": ep, "ce": ce}
            torch.save({"model": m.state_dict(), "epoch": ep, "ce": ce, "arm": a.arm}, rd / "best.tmp")
            os.replace(rd / "best.tmp", rd / "best.pt")
        if S["fired"] is None and ep * E < EPOCHS * E - DECAY and fires(S["hist"], ep, PATIENCE, REL):
            d = E * decay_epochs(ep, DECAY_FRAC, MIN_DECAY)
            stop = min(ep * E + d, EPOCHS * E)
            S["fired"] = {"epoch": ep, "step": ep * E, "decay_steps": stop - ep * E, "stop_step": stop}
            print(f"plateau at epoch {ep}: stop at {stop}", flush=True)
        torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "S": S, "init": init, "code": sha(__file__)}, rd / "last.tmp")
        os.replace(rd / "last.tmp", ck)
        print(f"epoch {ep}: train {tot / n_steps:.4f} selection {ce:.4f} best {S['best']} skipped {S['skipped']} {time.time() - t0:.0f} s", flush=True)
        if a.smoke and os.environ.get("STEP6_PIX_DIE_AFTER") == str(ep):      # the resume test's kill
            os._exit(9)
    put(rd / "done.json", {"arm": a.arm, "when": now(), "gpu": gpu, "init_sha256": init, "code_sha256": sha(__file__),
                           "steps": S["epoch"] * E if not a.smoke else S["epoch"] * n_steps, "last_weights_sha256": net_hash(m), "best_sha256": sha(rd / "best.pt"), "stats": st, **S})
    return 0


def cmd_predict(a) -> int:
    import torch
    import consistency_step6_read as R
    gpu = card(a.expect_gpu)
    rd = OUT / f"run_{a.arm}"
    d = json.loads((rd / "done.json").read_text())
    if sha(rd / "best.pt") != d["best_sha256"]:
        raise SystemExit("best.pt is not the run's")
    m = build_net()
    m.load_state_dict(torch.load(rd / "best.pt", map_location="cpu", weights_only=False)["model"])
    m.cuda().eval()
    mu, sd = (torch.tensor(d["stats"][k], dtype=torch.float32, device="cuda").view(1, -1, 1, 1) for k in ("mean", "std"))
    _, c = crops()
    te = c[c.split == "test"].sort_values("view")
    rows, views = te.row.to_numpy(), te.view.to_numpy(np.int64)
    sig, x, out = R.derangement(len(rows), 0), np.load(CACHE / f"{a.arm}.npy", mmap_mode="r"), rd / "maps"
    out.mkdir(exist_ok=True)
    for name, q in (("full", rows), ("wrong", rows[sig])):
        p = np.zeros((len(q), 224, 224), np.uint8)
        for i in range(0, len(q), 64):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                o = m((torch.from_numpy(np.asarray(x[q[i:i + 64]])).cuda().float() - mu) / sd).float()
            if not bool(torch.isfinite(o).all()):
                raise SystemExit(f"{name}: non-finite logits")
            o[:, IGNORE] = -torch.inf
            p[i:i + 64] = o.argmax(1).to(torch.uint8).cpu().numpy()
        np.save(out / f"{name}_L3.npy", p)
    put(out / "metadata.json", {"when": now(), "arm": a.arm, "gpu": gpu, "n": len(rows), "weights_sha256": d["best_sha256"],
                                "views_sha256": hashlib.sha256(views.tobytes()).hexdigest(), "code_sha256": sha(__file__),
                                "maps_sha256": {k: sha(out / f"{k}_L3.npy") for k in ("full", "wrong")}})
    print(f"predict {a.arm}: {len(rows)} crops", flush=True)
    return 0


# ---------------------------------------------------------------------------------------------------- the gates
def cmd_gate(a) -> int:
    import mm5b_root as MR
    from eo.geobench.s2 import dihedral
    v, c = crops()
    row_of, k_of = maps_of(v, c)
    P = np.load(CACHE / "P.npy", mmap_mode="r")
    ix, rng, res = ten_index(), np.random.default_rng(1), {}
    pick = v.iloc[np.sort(np.concatenate([rng.choice(np.flatnonzero(v.split == "train"), 40, False), rng.choice(np.flatnonzero(v.split != "train"), 24, False)]))]
    raw, sub = MR.raw_crops(pick, MR.Scenes())
    want = MR.encoder_input(raw, sub, "cpu")[:, ix].numpy().astype(np.float16)
    img = lambda w, dk=0, dr=0: dihedral(np.asarray(P[(row_of[w] + dr) % len(P)]), (k_of[w] + dk) % 8)
    eq = [np.array_equal(img(w), want[i]) for i, w in enumerate(pick.view)]
    c1 = [np.array_equal(img(w, 1), want[i]) for i, w in enumerate(pick.view)]
    c2 = [np.array_equal(img(w, 0, 1), want[i]) for i, w in enumerate(pick.view)]
    res["J1"] = {"ok": all(eq) and not any(c1) and not any(c2), "equal": sum(eq), "ctrl_next_k": sum(c1), "ctrl_next_crop": sum(c2), "n": len(pick)}
    tr, va = e6_dataset("train"), e6_dataset("val")
    test = set(c.row[c.split == "test"])
    rows = {row_of[w] for w in tr.views.view} | {row_of[w] for w in va.views.view}
    res["J2"] = {"ok": not rows & test and bool((rows | {min(test)}) & test) and len(rows) == 10116 + 1788, "crops": len(rows)}
    e6 = json.loads((E6 / "gate" / "H2.json").read_text()) if (E6 / "gate" / "H2.json").exists() else None
    s43 = e6_dataset("train", 43)
    vs = lambda d, e: np.asarray([d.view_at(i, e) for i in range(E * BATCH)])
    a0, a1 = [vs(tr, e) for e in range(3)], [vs(s43, e) for e in range(3)]
    ds2 = e6_dataset("train")
    res["J3"] = {"ok": all(np.array_equal(x, vs(ds2, e)) and len(set(row_of[w] for w in x)) == E * BATCH for e, x in enumerate(a0)) and not any(np.array_equal(x, y) for x, y in zip(a0, a1)),
                 "views_sha256": [hashlib.sha256(x.astype(np.int64).tobytes()).hexdigest() for x in a0], "e6_gate_H2_present": e6 is not None}
    h = [net_hash(build_net()), net_hash(build_net()), net_hash(build_net(43))]
    res["J4"] = {"ok": h[0] == h[1] != h[2], "init_sha256": h[0], "parameters": sum(p.numel() for p in build_net().parameters())}
    ok = all(r["ok"] for r in res.values())
    put(OUT / "gate.json", {"when": now(), "ok": ok, "code_sha256": sha(__file__), **res})
    print(json.dumps(res, indent=1), "\ngate", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------------- the read
def cmd_read(a) -> int:
    import consistency_step6_head as H
    import consistency_step6_read as R
    _, v, scene, S, truth, z, _ = H.setup()
    W = R.boot_weights(S)
    vh = hashlib.sha256(v.view.to_numpy(np.int64).tobytes()).hexdigest()
    e6_cm = np.load(E6 / "read_cms.npz")
    e6 = {lv: e6_cm[f"full_{lv}"] for lv in (1, 2, 3)}
    m6 = np.load(E6_MAPS / "full_L3.npy", mmap_mode="r")
    j6 = H.scene_cms(m6, truth, scene, S)
    ctl = H.scene_cms(np.roll(np.asarray(m6), 1, 0), truth, scene, S)
    j6_ok = all(np.array_equal(j6[lv], e6[lv]) for lv in (1, 2, 3)) and not np.array_equal(ctl[3], e6[3])
    print("J6", "PASS" if j6_ok else "FAIL")
    if not j6_ok:
        return 1
    stat = lambda cm: {lv: R.miou_stat(cm[lv], W) for lv in (1, 2, 3)}
    M, wrong, runs = {"head": stat(e6)}, {}, {}
    sp = [{lv: R.miou_stat(z[f"s5_{s}__{'dir' if lv == 3 else 'derive'}_{lv}"], W) for lv in (1, 2, 3)} for s in (42, 43)]
    M["sprime"] = {lv: (np.mean([x[lv][0] for x in sp]), np.mean([x[lv][1] for x in sp], 0)) for lv in (1, 2, 3)}
    per = {"head": e6[3]}
    for arm in a.arms.split(","):
        d = OUT / f"run_{arm}" / "maps"
        meta = json.loads((d / "metadata.json").read_text())
        if meta["n"] != len(v) or meta["views_sha256"] != vh or any(sha(d / f"{k}_L3.npy") != h for k, h in meta["maps_sha256"].items()):
            raise SystemExit(f"{d}: not this read's maps")
        cm = H.scene_cms(np.load(d / "full_L3.npy", mmap_mode="r"), truth, scene, S)
        w = H.scene_cms(np.load(d / "wrong_L3.npy", mmap_mode="r"), truth, scene, S)
        M[arm], per[arm] = stat(cm), cm[3]
        wrong[arm] = {"miou": 100 * R.miou_stat(w[3], W)[0], "ok": R.miou_stat(w[3], W)[0] < 0.5 * M[arm][3][0]}
        runs[arm] = {k: json.loads((OUT / f"run_{arm}" / "done.json").read_text())[k] for k in ("steps", "best", "fired", "hist", "train_loss", "skipped", "init_sha256", "views")}
    diff = lambda p, q: {f"L{lv}": {"delta": 100 * (M[p][lv][0] - M[q][lv][0]), "ci": [100 * x for x in R.interval(M[p][lv][1] - M[q][lv][1])]} for lv in (1, 2, 3)}
    pairs = [(p, q) for p, q in (("P", "T"), ("P", "head"), ("T", "head"), ("P", "sprime"), ("T", "sprime")) if p in M and q in M]
    D = {f"{p} - {q}": diff(p, q) for p, q in pairs}
    if "P" in runs and "T" in runs:
        n = min(len(runs["P"]["views"]), len(runs["T"]["views"]))
        same = runs["P"]["init_sha256"] == runs["T"]["init_sha256"] and all(list(runs["P"]["views"].values())[i] == list(runs["T"]["views"].values())[i] for i in range(n))
        if not same:
            raise SystemExit("the arms did not start alike or did not see the same views")
    ok = all(x["ok"] for x in wrong.values())
    r = {"when": now(), "code_sha256": sha(__file__), "controls_ok": bool(ok), "wrong_input": wrong, "differences": D, "runs": runs,
         "miou": {k: {f"L{lv}": 100 * float(x[lv][0]) for lv in (1, 2, 3)} for k, x in M.items()},
         "ci": {k: {f"L{lv}": [100 * y for y in R.interval(x[lv][1])] for lv in (1, 2, 3)} for k, x in M.items()},
         "reading": reading(D) if ok else "invalid: a wrong-image control failed"}
    iou = lambda m: 100 * np.diagonal(m.sum(0)) / np.maximum(m.sum(0).sum(0) + m.sum(0).sum(1) - np.diagonal(m.sum(0)), 1)
    r["classes"] = {k: dict(zip(H.NAMES3, iou(x).tolist())) for k, x in per.items()}
    tag = "".join(a.arms.split(","))
    put(OUT / f"read_{tag}.json", r)
    f = lambda x: f"{x['delta']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}]"
    md = [f"# E7: a U-Net on MM-5B's image before (P) and after (T) our tokenizer ({r['when']})", "", "| | L1 | L2 | L3 |", "|---|---|---|---|"]
    md += [f"| {k} | " + " | ".join(f"{x[l]:.2f}" for l in ("L1", "L2", "L3")) + " |" for k, x in r["miou"].items()]
    md += [f"| {k} | " + " | ".join(f(x[l]) for l in ("L1", "L2", "L3")) + " |" for k, x in D.items()]
    md += ["", f"Another crop's image at L3: { {k: round(x['miou'], 2) for k, x in wrong.items()} }; controls ok: {ok}", "", f"**Reading (6.12): {r['reading']}**", "",
           "| L3 class | " + " | ".join(per) + " |", "|---" * (len(per) + 1) + "|"]
    md += [f"| {n} | " + " | ".join(f"{r['classes'][k][n]:.1f}" for k in per) + " |" for n in H.NAMES3]
    (OUT / f"read_{tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if ok else 1


def reading(D: dict) -> str:
    """6.12's reading, fixed before any number."""
    if "P - head" not in D:
        return "none without P"
    d, ci = D["P - head"]["L3"]["delta"], D["P - head"]["L3"]["ci"]
    if d < MARGIN:
        return "the U-Net gets no further than our decoder: this fits our data and protocol setting the level, or a weak U-Net"
    if d <= 6 or ci[0] <= 0:
        return "unclear: nothing is attributed"
    if "P - T" not in D:
        return "the loss lies after the pixels; T is needed to split it"
    g = lambda x: x["delta"] >= MARGIN and x["ci"][0] > 0
    pt, th = D["P - T"]["L3"], D["T - head"]["L3"]
    return ("the loss lies after the pixels: P - T, at most what the image tokens lose, is " + (f"{pt['delta']:.2f}" if g(pt) else "not separated")
            + "; T - head, our model against an ImageNet U-Net on the same tokens, is " + (f"{th['delta']:.2f}" if g(th) else "not separated"))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("cache", "gate"):
        sub.add_parser(n)
    for n in ("steps", "decode", "train", "predict"):
        p = sub.add_parser(n)
        p.add_argument("--expect-gpu", default="TITAN V")
        if n in ("train", "predict"):
            p.add_argument("--arm", required=True, choices=("P", "T"))
        if n == "train":
            p.add_argument("--smoke", choices=("cpu", "gpu"))
    sub.add_parser("read").add_argument("--arms", default="P,T")
    a = ap.parse_args()
    return {"cache": cmd_cache, "gate": cmd_gate, "steps": cmd_steps, "decode": cmd_decode, "train": cmd_train, "predict": cmd_predict, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
