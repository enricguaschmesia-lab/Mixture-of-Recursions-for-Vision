#!/usr/bin/env python
"""Paper C, TerraMind-B fine-tuned on MM-5B with one decoder per label level: checks, training, and stage 1's choice.

`mor` env. The network is terramind_ft_cost.ThreeLevels (TerraTorch's own parts); crops, views and the plateau stop are
the ones our models and the pixel U-Net used (consistency_step6_pix). Commands:
    tokens                     CPU  does TerraMind read our stored S2 codes correctly? (rule below)
    gate                       CPU  K1-K10 below
    train --way .. --lr ..     GPU  one run, resumable
    next                       CPU  stage 1's rule: the next run's arguments, or the choice
Every run and record goes under TMFT_OUT (default /data/enric/reports/paper_c/consistency/tmft).

GATES, each with a control that must fail
K1  the batch the network gets equals the tokenizer's own input, bands B01 and B09 filled on the fly (control: B01 := B02)
K2  that batch, through our tokenizer, gives the stored tokens, >= 99.9% (control: the next crop's). On a card, as the tokens were
    made: a CPU flips a few more. The scenes' exact pixels are read beside it: the cache is rounded to 16 bits
K3  the encoder equals the released file, tensor by tensor (control: a fresh init)
K4  no test crop among training and selection rows (control: one planted)
K5  both seeds see the views our own runs recorded (control: the other seed's)
K6  image and labels read from disk equal the dataset's, turned alike (control: one turn further)
K7  the scorer gives a stored map's published mIoU (control: the map moved by one crop); the true maps read 1.0 and half of
    L2 moved to a wrong parent reads 0.5 in agreement
K8  stage 1's rule on made-up tables: edge, margin, close calls, checks (control: a wrong margin changes the choice)
K9  a run stopped after an epoch and resumed ends where an uninterrupted one does (CPU, tiny; control: another seed)
K10 every other setting runs (frozen, UPerNet, the released schedule, ten bands, tokens); a frozen encoder does not move (control: a
    trained one does)

THE TOKEN CHECK (fixed before its numbers): 200 selection crops, the encoder's last layer, each path centred on its own mean over
the crops, cosine. Same crop: the nearest of 200 pixel features is the crop's own for >= 10 crops (chance 1); with the code ids
permuted, <= 5. Same place: within a crop, a patch's token feature finds its own patch among 196 at >= 5 times chance; with the
grid of codes transposed the rate falls below half.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(REPO / "eo"), str(Path(__file__).resolve().parent)]
import consistency_step6_pix as PX                                                   # noqa: E402

OUT = Path(os.environ.get("TMFT_OUT", "/data/enric/reports/paper_c/consistency/tmft"))
RUNS = OUT / "runs"
CKPT = Path("/data/enric/hf/hub/models--ibm-esa-geospatial--TerraMind-1.0-base/snapshots/"
            "fb96c70d0a5f68dcc44030b89cbfd8ec3fb0c67a/TerraMind_v1_base.pt")
TEN_TT = ["BLUE", "GREEN", "RED", "RED_EDGE_1", "RED_EDGE_2", "RED_EDGE_3", "NIR_BROAD", "NIR_NARROW", "SWIR_1", "SWIR_2"]
E, BATCH, WARM = PX.E, PX.BATCH, PX.WARM
WD, CLIP = 0.05, 1.0
EPOCHS = {"plateau": 50, "halve": 100, "fixed": 25}
FULL_TO = 18                                              # "fixed": the full rate to the end of this epoch, then linearly to 0
HALVE_PATIENCE, SAVE_EVERY = 5, 3
NCLS = {1: 4, 2: 9, 3: 18}
RECORDED = {42: PX.OUT / "run_P" / "done.json", 43: PX.OUT / "s43" / "run_P" / "done.json"}       # the views our own runs saw
now, sha, put = PX.now, PX.sha, PX.put
CODE = sha(__file__)                                      # the code this process loaded, whatever the file holds later
rss = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)       # with the mapped pages of files


def own() -> float:
    """GB of main memory this process holds itself now (no mapped file pages, which the system can drop)."""
    return round(sum(int(x.split()[1]) for x in open("/proc/self/status") if x.startswith(("RssAnon", "RssShmem"))) / 2 ** 20, 2)


def parents():
    """L3 class (0-18) -> its L1 and L2 class; 0 stays 0."""
    import mm5b_checks as MC
    return {1: np.array([0] + [MC.L3_TO_L1[i] for i in range(1, 19)], np.uint8),
            2: np.array([0] + [MC.L3_TO_L2[i] for i in range(1, 19)], np.uint8), 3: np.arange(19, dtype=np.uint8)}


# --------------------------------------------------------------------------------------------------- the data
class Rows:
    """Positioned reads from an .npy file, one row at a time: no memory map, so main memory stays small."""

    def __init__(self, path):
        with open(path, "rb") as f:
            v = np.lib.format.read_magic(f)
            shape, fortran, self.dtype = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
            self.at = f.tell()
        assert not fortran
        self.n, self.shape = shape[0], shape[1:]
        self.size = int(np.prod(self.shape)) * self.dtype.itemsize
        self.fd = os.open(path, os.O_RDONLY)

    def __getitem__(self, i: int) -> np.ndarray:
        i = int(i)
        if not 0 <= i < self.n:
            raise IndexError(i)
        x = np.empty(self.shape, self.dtype)
        if os.preadv(self.fd, [memoryview(x).cast("B")], self.at + i * self.size) != self.size:
            raise OSError(f"short read at row {i}")
        return x


class Data:
    """view -> (its input, its L3 labels), both turned to the view's orientation."""

    def __init__(self, source: str = "pixels"):
        self.v, self.c = PX.crops()
        self.row_of, self.k_of = PX.maps_of(self.v, self.c)
        self.source = source
        if source == "tokens":
            self.x = np.load(PX.TOK / "S2L2A_tok224" / "tokens.npy")
            assert self.x.shape == (len(self.v), 196) and int(self.x.max()) < 15360
        else:
            self.x = Rows(PX.CACHE / {"pixels": "P.npy", "ten": "P.npy", "rebuilt": "T.npy"}[source])
        lab = PX.TOK / "LABELS_L3"
        self.y = Rows(lab / "labels.npy")
        at = {int(s): i for i, s in enumerate(np.load(lab / "samples.npy"))}
        self.lab_of = {int(w): at[int(s)] for w, s, p in zip(self.v.view, self.v.sample_idx, self.v.split) if p != "test"}

    def image(self, view: int) -> np.ndarray:
        from eo.geobench.s2 import dihedral
        if self.source == "tokens":                                       # each orientation has its own stored codes
            return self.x[int(view)].astype(np.int64).reshape(14, 14)
        return dihedral(self.x[self.row_of[int(view)]], self.k_of[int(view)])

    def label(self, view: int) -> np.ndarray:
        from eo.geobench.s2 import dihedral
        return dihedral(self.y[self.lab_of[int(view)]], self.k_of[int(view)])

    def batches(self, views, image_views=None, bs: int = BATCH, threads: int = 3, ahead: int = 4):
        """(images, labels) in order, read by a few threads a few batches ahead. image_views: another crop's image."""
        import torch
        iv = views if image_views is None else image_views
        chunks = [(views[i:i + bs], iv[i:i + bs]) for i in range(0, len(views), bs)]
        with ThreadPoolExecutor(threads) as ex:
            q, k = [], 0
            submit = lambda c: [ex.submit(lambda a, b: (self.image(b), self.label(a)), a, b) for a, b in zip(*c)]
            while q or k < len(chunks):
                while k < len(chunks) and len(q) < ahead:
                    q.append(submit(chunks[k]))
                    k += 1
                g = [f.result() for f in q.pop(0)]
                yield torch.from_numpy(np.stack([a for a, _ in g])), torch.from_numpy(np.stack([b for _, b in g]))


def fill12(z10):
    """The cache's ten standardized bands -> the tokenizer's twelve: B01 and B09 by the root's linear rule in DN. A pixel with no
    data is 0 in all ten (the mean) and stays 0 in all twelve."""
    import torch
    from eo.geobench import s2 as G
    z = z10.float()
    ix = PX.ten_index()
    m, s = (torch.tensor(a, device=z.device)[ix].view(1, -1, 1, 1) for a in (G._MEAN, G._STD))
    x = G.standardize(G.assemble_pastis(z * s + m, G.CHOSEN_IMPUTATION))
    x[:, ix] = z
    return torch.where((z == 0).all(1, keepdim=True), torch.zeros_like(x), x)


# ------------------------------------------------------------------------------------------------- the network
def build(source: str, decoder: str, levels=(1, 2, 3), seed: int = 42, pretrained: bool = True):
    import functools
    import torch
    from terramind_ft_cost import CLASSES, ThreeLevels
    from terratorch.registry import BACKBONE_REGISTRY as B
    torch.manual_seed(seed)
    load = torch.load
    torch.load = functools.partial(load, mmap=True)            # the released file is 1.5 GB: map it, do not copy it
    try:
        m = ThreeLevels(CLASSES["mm5b"], decoder, ("S2L2A",), pretrained and source not in ("tokens", "ten"), levels)
        if source == "tokens":
            m.encoder = B.build("terramind_v1_base", pretrained=pretrained, modalities=["tok_sen2l2a@224"], merge_method="mean")
            m.encoder.tokenizer = torch.nn.ModuleDict()        # else terratorch tries to encode the ids it is given
        elif source == "ten":
            m.encoder = B.build("terramind_v1_base", pretrained=pretrained, modalities=["S2L2A"], bands={"S2L2A": TEN_TT}, merge_method="mean")
    finally:
        torch.load = load
    torch.set_float32_matmul_precision("highest")              # importing terratorch lowers it
    return m


def forward(m, x, source: str):
    if source == "tokens":
        return m.encoder({"tok_sen2l2a@224": x})
    return m.encoder({"S2L2A": x.float() if source == "ten" else fill12(x)})


def heads(m, f):
    return {k: h(f, (224, 224)) for k, h in m.levels.items()}


def run_name(a) -> str:
    lv = "" if a.levels == [1, 2, 3] else "_L" + "".join(map(str, a.levels))
    return f"mm5b_{a.input}{lv}_{a.way}_{a.decoder}_lr{a.lr:g}_{a.schedule}_s{a.seed}" + ("_repeat" if a.repeat else "") + ("_smoke" if a.smoke else "")


def top_epoch(miou: dict, hist: dict) -> int:
    """The save TerraMind is read at: the epoch with the highest selection mIoU averaged over the levels trained; a tie goes to the
    lower loss."""
    return int(max(miou, key=lambda e: (round(float(np.mean(list(miou[e].values()))), 9), -hist[e])))


def score(cm: np.ndarray) -> float:
    import consistency_step6_read as R
    return 100 * float(R.miou(cm))


def fixed_factor(step: int) -> float:
    """25 epochs whatever the losses do: one of warm-up, the full rate to the end of epoch 18, a linear decay to 0 over the last 7."""
    if step < WARM:
        return step / WARM
    return min(1.0, max(0.0, (EPOCHS["fixed"] * E - step) / ((EPOCHS["fixed"] - FULL_TO) * E)))


def cmd_train(a) -> int:
    import torch
    import torch.nn.functional as F
    from eo.train.plateau_stop import decay_epochs, fires
    dev = "cpu" if a.smoke == "cpu" else "cuda"
    gpu = "cpu" if dev == "cpu" else PX.card(a.expect_gpu)
    rd = RUNS / run_name(a)
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "done.json").exists():
        print("done already")
        return 0
    D, par = Data(a.input), {k: torch.from_numpy(v.astype(np.int64)).to(dev) for k, v in parents().items()}
    tr = PX.e6_dataset("train", a.seed)
    val = np.sort(D.v.view[D.v.split == "val"].to_numpy())
    recorded = json.loads(RECORDED[a.seed].read_text())["views"] if a.seed in RECORDED else {}
    m = build(a.input, a.decoder, a.levels, a.seed)
    if a.way == "frozen":
        m.encoder.requires_grad_(False)
    init, enc0 = PX.net_hash(m), PX.net_hash(m.encoder)
    m.to(dev)
    par_ = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(par_, lr=a.lr, weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda")
    S = {"epoch": 0, "hist": {}, "level_loss": {}, "miou": {}, "train_loss": {}, "fired": None, "best": None, "skipped": 0,
         "views": {}, "top": None, "factor": 1.0, "stall_from": 0, "seconds": 0.0}
    ck, bestf = rd / "last.pt", lambda e: rd / f"best_e{e}.pt"                      # both saves: lowest loss, highest mIoU
    cfg = {k: v for k, v in vars(a).items() if k not in ("cmd", "expect_gpu", "die_after")}
    if ck.exists():
        z = torch.load(ck, map_location=dev, weights_only=False)
        if z["init"] != init or z["code"] != CODE or z["cfg"] != cfg:
            raise SystemExit("last.pt is another init's, setting's or version's")
        m.load_state_dict(z["model"]), opt.load_state_dict(z["opt"]), scaler.load_state_dict(z["scaler"])
        S = z["S"]
        del z
        print(f"resumed after epoch {S['epoch']}", flush=True)
    n_ep, n_steps, bs = (2, 2, 2) if a.smoke else (EPOCHS[a.schedule], E, BATCH)
    if a.smoke:
        val = val[::400]
    warm = 1 if a.smoke else WARM

    def evaluate(image_views=None):
        """The selection loss (mean of the levels' pixel means), each level's loss, and its confusion matrix."""
        m.eval()
        s, n = {k: 0.0 for k in m.levels}, 0
        cm = {k: np.zeros((NCLS[int(k[1])],) * 2, np.int64) for k in m.levels}
        with torch.no_grad():
            for x, y in D.batches(val, image_views, bs=bs):
                x, y = x.to(dev), y.to(dev).long()
                with amp():
                    o = heads(m, forward(m, x, a.input))
                L = y > 0
                n += int(L.sum())
                for k, q in o.items():
                    q, lv = q.float(), int(k[1])
                    t = par[lv][y]
                    s[k] += float(F.cross_entropy(q, t, ignore_index=0, reduction="sum"))
                    q[:, 0] = -torch.inf                                      # no model may answer "unlabelled"
                    c = NCLS[lv]
                    cm[k] += torch.bincount((t[L] - 1) * c + q.argmax(1)[L] - 1, minlength=c * c).reshape(c, c).cpu().numpy()
        lev = {k: v / n for k, v in s.items()}
        return float(np.mean(list(lev.values()))), lev, cm

    def factor(step: int) -> float:
        if step < warm:
            return step / warm
        if a.schedule == "halve":
            return S["factor"]
        if a.schedule == "fixed":
            return fixed_factor(step)
        t0, d = (S["fired"]["step"], S["fired"]["decay_steps"]) if S["fired"] else (PX.EPOCHS * E - PX.DECAY, PX.DECAY)
        return 1.0 if step < t0 else max(0.0, (t0 + d - step) / d)

    bad, diverged = 0, None
    while S["epoch"] < n_ep and not (S["fired"] and S["epoch"] * E >= S["fired"]["stop_step"]) and not diverged:
        e, t0 = S["epoch"], time.time()
        views = np.asarray([tr.view_at(i, e) for i in range(E * BATCH)], np.int64)
        S["views"][e] = hashlib.sha256(views.tobytes()).hexdigest()
        if str(e) in recorded and recorded[str(e)] != S["views"][e]:
            raise SystemExit(f"epoch {e}: not the views our own seed-{a.seed} run saw")
        torch.manual_seed(1000 * a.seed + e)                                  # dropout: the same after a resume
        m.train()
        if a.way == "frozen":
            m.encoder.eval()
        tot = cnt = 0.0
        for j, (x, y) in enumerate(D.batches(views[:n_steps * bs], bs=bs)):
            f = factor((e * n_steps if a.smoke else e * E) + j)
            for g in opt.param_groups:
                g["lr"] = a.lr * f
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True).long()
            with amp():
                with torch.set_grad_enabled(a.way != "frozen"):
                    ft = forward(m, x, a.input)
                o = heads(m, ft)
            loss = sum(F.cross_entropy(q.float(), par[int(k[1])][y], ignore_index=0) for k, q in o.items()) / len(o)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(par_, CLIP))
            scaler.step(opt)
            scaler.update()
            l = float(loss.detach())
            S["skipped"] += int(not math.isfinite(gn))
            bad = 0 if math.isfinite(l) and math.isfinite(gn) else bad + 1
            if math.isfinite(l):
                tot, cnt = tot + l, cnt + 1
            if bad >= 30:                                                     # the scaler's own skips are single steps
                diverged = {"epoch": e, "step": j}
                break
        if diverged:
            break
        ce, lev, cm = evaluate()
        S["epoch"] = ep = e + 1
        S["hist"][ep], S["level_loss"][ep], S["train_loss"][ep] = ce, lev, tot / max(cnt, 1)
        S["miou"][ep] = {k: score(c) for k, c in cm.items()}
        if not math.isfinite(ce):
            diverged = {"epoch": e, "step": "selection"}
            break
        if S["best"] is None or ce < S["best"]["ce"]:
            S["best"] = {"epoch": ep, "ce": ce, "level_loss": lev, "miou": S["miou"][ep], "mean_miou": float(np.mean(list(S["miou"][ep].values())))}
        S["top"] = top_epoch(S["miou"], S["hist"])
        if ep in (S["best"]["epoch"], S["top"]):
            torch.save(m.state_dict(), bestf(ep))
        if a.schedule == "halve":                                             # ReduceLROnPlateau's rule: > patience epochs without a new low
            if S["best"]["epoch"] == ep:
                S["stall_from"] = ep
            elif ep - S["stall_from"] > HALVE_PATIENCE:
                S["factor"], S["stall_from"] = S["factor"] * 0.5, ep
        elif a.schedule == "plateau" and S["fired"] is None and ep * E < PX.EPOCHS * E - PX.DECAY and fires(S["hist"], ep, PX.PATIENCE, PX.REL):
            d = E * decay_epochs(ep, PX.DECAY_FRAC, PX.MIN_DECAY)
            stop = min(ep * E + d, PX.EPOCHS * E)
            S["fired"] = {"epoch": ep, "step": ep * E, "decay_steps": stop - ep * E, "stop_step": stop}
        S["seconds"] += time.time() - t0
        print(f"epoch {ep}: train {S['train_loss'][ep]:.4f} selection {ce:.4f} L3 {lev.get('L3', math.nan):.4f} mIoU "
              + " ".join(f"{k} {v:.1f}" for k, v in S["miou"][ep].items()) + f" lowest loss e{S['best']['epoch']} best score e{S['top']} lr x{f:.3f} skipped {S['skipped']} "
              f"{time.time() - t0:.0f} s, main memory {own()} GB" + (f" | plateau: stop at {S['fired']['stop_step'] // E}" if S["fired"] else ""), flush=True)
        if a.smoke or ep % SAVE_EVERY == 0:
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "S": S, "init": init,
                        "code": CODE, "cfg": cfg}, rd / "last.tmp")
            os.replace(rd / "last.tmp", ck)
            for p in rd.glob("best_e*.pt"):                                   # only the bests this save no longer needs
                if p not in (bestf(S["best"]["epoch"]), bestf(S["top"])):
                    p.unlink()
        if a.die_after == ep:
            os._exit(9)
    last, moved = PX.net_hash(m) if a.smoke else None, PX.net_hash(m.encoder) != enc0
    r = {"run": run_name(a), "cfg": cfg, "when": now(), "gpu": gpu, "init_sha256": init, "code_sha256": CODE, "diverged": diverged,
         "recorded_views_checked": sorted(int(k) for k in recorded if int(k) in S["views"]), "wd": WD, "clip": CLIP}
    if not diverged:
        bf = bestf(S["best"]["epoch"])
        m.load_state_dict(torch.load(bf, map_location=dev))
        ce, _, cm = evaluate()
        import consistency_step6_read as R
        _, _, cw = evaluate(val[R.derangement(len(val), 0)])
        full, wrong = ({k: score(c) for k, c in x.items()} for x in (cm, cw))
        k = f"L{max(a.levels)}"
        r |= {"best_file": bf.name, "best_sha256": sha(bf), "reread_ce": ce, "reread_ok": abs(ce - S["best"]["ce"]) < 1e-3,
              "selection_miou": full, "wrong_image_miou": wrong, "wrong_image_ok": wrong[k] < 0.5 * full[k],
              "cm": {q: c.tolist() for q, c in cm.items()}}
        tf_ = bestf(S["top"])                                                 # the same, at the best-scoring save
        m.load_state_dict(torch.load(tf_, map_location=dev))
        ce, _, cm = evaluate()
        _, _, cw = evaluate(val[R.derangement(len(val), 0)])
        full, wrong = ({q: score(c) for q, c in x.items()} for x in (cm, cw))
        r |= {"top_file": tf_.name, "top_sha256": sha(tf_), "top_miou": full, "top_wrong_image_miou": wrong,
              "top_ok": max(abs(full[q] - S["miou"][S["top"]][q]) for q in full) < 0.1 and wrong[k] < 0.5 * full[k]}
    r |= {"last_weights_sha256": last, "encoder_moved": moved, "main_memory_GB": own(), "main_memory_peak_with_files_GB": rss(),
          "card_memory_GB": None if dev == "cpu" else round(torch.cuda.max_memory_reserved() / 2 ** 30, 2), **S}
    put(rd / "done.json", r)
    for p in rd.glob("best_e*.pt"):                                           # this run's own earlier bests
        if not diverged and p.name not in (r["best_file"], r["top_file"]):
            p.unlink()
    if ck.exists() and not a.smoke:
        ck.unlink()                                                           # 1.6 GB of our own optimizer state, no longer needed
    print(json.dumps({q: r.get(q) for q in ("run", "diverged", "selection_miou", "wrong_image_miou", "wrong_image_ok", "reread_ok", "top_miou", "top_ok", "seconds")}), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------- stage 1's rule
GRID = [("all", "unet", x) for x in (2e-5, 1e-4, 5e-4)] + [("all", "upernet", x) for x in (2e-5, 1e-4, 5e-4)] \
    + [("frozen", "upernet", x) for x in (1e-4, 5e-4, 2.5e-3)]
RELEASED = GRID[0]


def decide(done: dict, floor: float = 1.0) -> dict:
    """Stage 1, from {(way, decoder, lr, schedule, input, seed): mean selection mIoU over the levels} (a diverged run is 0).
    Returns {"run": key} for the next run, or {"choice": ...}."""
    key = lambda s, seed=42, sch="plateau", inp="pixels": (*s, sch, inp, seed)
    for s in (key(RELEASED), key(RELEASED, 43)):
        if s not in done:
            return {"run": s}
    M = max(floor, abs(done[key(RELEASED)] - done[key(RELEASED, 43)]))
    for s in GRID:
        if key(s) not in done:
            return {"run": key(s), "margin": M}
    best = max(GRID, key=lambda s: done[key(s)])
    row = [s for s in GRID if s[:2] == best[:2]]
    tried = list(GRID)
    if best in (row[0], row[-1]):                                             # once, a factor of 5 beyond the end of its row
        far = (*best[:2], float(f"{best[2] / 5 if best == row[0] else best[2] * 5:.6g}"))
        if key(far) not in done:
            return {"run": key(far), "margin": M, "why": "edge"}
        tried.append(far)
    rank = sorted(tried, key=lambda s: -done[key(s)])
    close = [s for s in rank if done[key(rank[0])] - done[key(s)] <= M][:3]
    if len(close) > 1:
        for s in close:
            if key(s, 43) not in done:
                return {"run": key(s, 43), "margin": M, "why": "close call"}
        win = max(close, key=lambda s: done[key(s)] + done[key(s, 43)])
    else:
        win = close[0]
    sch, inp, notes = "plateau", "pixels", {}
    if key(win, 42, "halve") not in done:
        return {"run": key(win, 42, "halve"), "margin": M, "why": "schedule check"}
    notes["schedule_gain"] = done[key(win, 42, "halve")] - done[key(win)]
    if notes["schedule_gain"] > M:
        sch = "halve"
    if key(win, 42, sch, "ten") not in done:
        return {"run": key(win, 42, sch, "ten"), "margin": M, "why": "ten real bands"}
    notes["ten_band_gain"] = done[key(win, 42, sch, "ten")] - done[key(win, 42, sch)]
    if notes["ten_band_gain"] > M:
        inp = "ten"
    return {"choice": {"way": win[0], "decoder": win[1], "lr": win[2], "schedule": sch, "input": inp}, "margin": M, "close": close, **notes}


def cmd_next(a) -> int:
    """Prints the next run's arguments for `train`, or CHOICE; writes stage1.json."""
    done, low, rows = {}, {}, []
    for p in sorted(RUNS.glob("mm5b_*/done.json")):
        d = json.loads(p.read_text())
        c = d["cfg"]
        if c["smoke"] or c["levels"] != [1, 2, 3] or c["input"] not in ("pixels", "ten"):
            continue
        if not d["diverged"] and not (d["reread_ok"] and d["wrong_image_ok"] and d.get("top_ok", True)):
            print(f"STOP {d['run']}: its saved weights or its wrong-image control failed")
            return 3
        if c.get("repeat"):                                                   # a repeat only supplies weights: nothing is picked again
            continue
        top = None if d["diverged"] else str(top_epoch(d["miou"], d["hist"]))
        mean_of = lambda x: 0.0 if d["diverged"] else float(np.mean(list(x.values())))
        k = (c["way"], c["decoder"], c["lr"], c["schedule"], c["input"], c["seed"])
        done[k], low[k] = mean_of((d["miou"] or {}).get(top, {})), mean_of((d["best"] or {}).get("miou", {}))
        rows.append({"run": d["run"], "mean_miou": done[k], "miou": d["miou"].get(top), "epoch": top, "stored": "top_file" in d, "at_lowest_loss": low[k],
                     "miou_at_lowest_loss": (d["best"] or {}).get("miou"), "L3_loss_at_lowest_loss": ((d["best"] or {}).get("level_loss") or {}).get("L3"),
                     "epochs": d["epoch"], "diverged": d["diverged"]})
    r = decide(done)
    put(OUT / "stage1.json", {"when": now(), **r, "runs": sorted(rows, key=lambda x: -x["mean_miou"])})
    if "choice" in r:
        print("CHOICE", json.dumps(r["choice"]))
    else:
        w, d, lr, sch, inp, seed = r["run"]
        print(f"--way {w} --decoder {d} --lr {lr:g} --schedule {sch} --input {inp} --seed {seed}")
    return 0


# --------------------------------------------------------------------------------------------- the token check
def cmd_tokens(a) -> int:
    import torch
    torch.set_num_threads(4)
    D = Data("pixels")
    val = D.c[D.c.split == "val"]
    pick = val.iloc[np.sort(np.random.default_rng(0).choice(len(val), 200, replace=False))]
    codes = np.load(PX.TOK / "S2L2A_tok224" / "tokens.npy", mmap_mode="r")[pick.view.values].astype(np.int64).reshape(-1, 14, 14)
    perm = np.random.default_rng(1).permutation(15360)
    pix, tok = build("pixels", "unet", (3,)).eval(), build("tokens", "unet", (3,)).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pix, tok = pix.to(dev), tok.to(dev)
    enc = lambda m, src, get: torch.cat([forward(m, get(i).to(dev), src)[-1].float().cpu() for i in range(0, 200, 20)])
    with torch.no_grad():
        f = {"pixels": enc(pix, "pixels", lambda i: torch.from_numpy(np.stack([D.image(w) for w in pick.view.values[i:i + 20]])))}
        for k, c in (("tokens", codes), ("permuted ids", perm[codes]), ("transposed grid", codes.transpose(0, 2, 1).copy())):
            f[k] = enc(tok, "tokens", lambda i: torch.from_numpy(c[i:i + 20]))
    if any(tuple(x.shape) != (200, 196, 768) or not bool(torch.isfinite(x).all()) for x in f.values()):
        raise SystemExit({k: tuple(x.shape) for k, x in f.items()})
    n = torch.nn.functional.normalize
    g = {k: n(x.mean(1) - x.mean((0, 1)), dim=-1) for k, x in f.items()}              # the crop's mean patch, centred over crops
    h = {k: n(x - x.mean(0), dim=-1) for k, x in f.items()}                           # each place centred over crops
    crop = {k: int((g[k] @ g["pixels"].T).argmax(1).eq(torch.arange(200)).sum()) for k in f}
    place = {k: float((h[k] @ h["pixels"].transpose(1, 2)).argmax(-1).eq(torch.arange(196)).float().mean()) * 196 for k in f}
    r = {"when": now(), "same_crop_of_200 (chance 1)": crop, "same_place_times_chance": place, "code_sha256": CODE, "views": pick.view.tolist(),
         "layers": len(forward(tok, torch.from_numpy(codes[:2]).to(dev), "tokens")), "main_memory_GB": own(), "device": dev}
    r["ok_crop"] = crop["tokens"] >= 10 and crop["permuted ids"] <= 5
    r["ok_place"] = place["tokens"] >= 5 and place["transposed grid"] < 0.5 * place["tokens"]
    r["ok"] = r["ok_crop"] and r["ok_place"]
    put(OUT / "token_check.json", r)
    print(json.dumps({k: v for k, v in r.items() if k != "views"}, indent=1))
    return 0 if r["ok"] else 1


# ---------------------------------------------------------------------------------------------------- the gates
def k1_k2(D) -> dict:
    """32 crops of the two selection scenes with the fewest crops: against the raw scenes; then 64 crops through the tokenizer."""
    import torch
    import mm5b_root as MR
    val = D.c[D.c.split == "val"]
    sc = val.scene.value_counts().index[-2:]
    pk = val[val.scene.isin(sc)].groupby("scene").head(16)
    S, want = MR.Scenes(), []
    for _, g in pk.groupby("scene", sort=False):
        raw, sub = MR.raw_crops(g, S)
        want.append(MR.encoder_input(raw, sub, "cpu"))
    want = torch.cat(want)
    x10 = torch.from_numpy(np.stack([D.image(w) for w in np.concatenate([g.view.values for _, g in pk.groupby("scene", sort=False)])]))
    got = fill12(x10)
    copy = got.clone()
    copy[:, 0] = got[:, 1]
    err = lambda q: float((q - want).abs().max())
    r1 = {"ok": err(got) < 0.01 < err(copy), "largest_difference_in_std": err(got), "ctrl_B01_is_B02": err(copy), "crops": len(pk), "scenes": len(sc)}
    del S
    from terramesh_tok import tokenizers as T
    sys.path.insert(0, str(REPO / "eo" / "scripts"))
    from tokenize_geobench import encode_fixed
    p2 = D.c[D.c.split != "test"].iloc[np.random.default_rng(3).choice(int((D.c.split != "test").sum()), 64, replace=False)]
    if not torch.cuda.is_available():
        return {"K1": r1, "K2": {"ok": False, "why": "needs a card"}}
    tok = T.build("S2L2A", "cuda")
    torch.set_float32_matmul_precision("highest")
    x = fill12(torch.from_numpy(np.stack([D.image(w) for w in p2.view.values])).cuda())
    g = encode_fixed(tok, x)
    st = np.load(PX.TOK / "S2L2A_tok224" / "tokens.npy", mmap_mode="r")
    v1 = np.concatenate([q.view.values for _, q in pk.groupby("scene", sort=False)])
    exact = float((encode_fixed(tok, want.cuda()) == st[v1].astype(np.int64)).mean())
    w = np.load(PX.TOK / "S2L2A_tok224" / "tokens.npy", mmap_mode="r")[p2.view.values].astype(np.int64)
    eq, ct = float((g == w).mean()), float((g == np.roll(w, 1, 0)).mean())
    return {"K1": r1, "K2": {"ok": eq >= 0.999 and exact >= 0.999 and ct < 0.5, "exact_pixels_tokens_equal": exact, "tokens_equal": eq, "ctrl_next_crop": ct, "crops": 64}}


def k3() -> dict:
    import torch
    z = torch.load(CKPT, map_location="cpu", weights_only=True, mmap=True)
    out = {}
    for src in ("pixels", "tokens"):
        same = lambda m: [k for k, v in m.encoder.state_dict().items() if k in z and v.shape == z[k].shape and torch.equal(v, z[k])]
        m = build(src, "unet", (3,))
        names = [k for k, _ in m.encoder.named_parameters()]
        s, fresh = same(m), same(build(src, "unet", (3,), pretrained=False))
        out[src] = {"parameters": len(names), "equal": len(set(s) & set(names)), "not_in_file": [k for k in names if k not in z],
                    "ctrl_fresh_equal": sorted(set(fresh) & set(names))}
    ok = all(v["equal"] == v["parameters"] and len(v["ctrl_fresh_equal"]) < 0.1 * v["parameters"] for v in out.values())
    return {"K3": {"ok": ok, **out}}


def k4_k6(D) -> dict:
    v = D.v
    tr = {s: PX.e6_dataset("train", s) for s in (42, 43)}
    va = PX.e6_dataset("val")
    test = set(D.c.row[D.c.split == "test"])
    rows = {D.row_of[w] for w in tr[42].views.view} | {D.row_of[w] for w in np.sort(v.view[v.split == "val"].to_numpy())}
    k4 = {"ok": not rows & test and bool((rows | {min(test)}) & test) and len(rows) == 11904, "crops": len(rows)}
    h = lambda s, e: hashlib.sha256(np.asarray([tr[s].view_at(i, e) for i in range(E * BATCH)], np.int64).tobytes()).hexdigest()
    rec = {s: json.loads(p.read_text())["views"] for s, p in RECORDED.items()}
    k5 = {"ok": all(h(s, e) == rec[s][str(e)] != rec[85 - s][str(e)] for s in (42, 43) for e in (0, 1, 7)), "epochs": [0, 1, 7]}
    rng = np.random.default_rng(5)
    pick = [(tr[42], w) for w in rng.choice(tr[42].views.view, 150, False)] + [(va, w) for w in rng.choice(va.views.view, 50, False)]
    lab, ctl, pairs = 0, 0, 0
    from eo.geobench.s2 import dihedral
    P = np.load(PX.CACHE / "P.npy", mmap_mode="r")
    for ds, w in pick:
        q = D.label(w)
        lab += np.array_equal(q, ds.view_label(w))
        k = D.k_of[int(w)]
        nxt = dihedral(D.y[D.lab_of[int(w)]], (k + 1) % 8)
        ctl += np.array_equal(nxt, ds.view_label(w))
        pairs += np.array_equal(D.image(w), dihedral(np.asarray(P[D.row_of[int(w)]]), k))
    k6 = {"ok": lab == pairs == 200 and ctl < 20, "labels_equal": lab, "images_equal": pairs, "ctrl_one_turn_further": ctl, "n": 200,
          "note": "the control can match where a crop holds one class only"}
    return {"K4": k4, "K5": k5, "K6": k6}


def k7() -> dict:
    """The pixel U-Net's stored test maps (ours, published) against its stored read; then the agreement of made-up maps."""
    import consistency_step6_head as H
    import consistency_step6_read as R
    _, v, scene, S, truth, _, _ = H.setup()
    m = np.load(PX.OUT / "run_P" / "maps" / "full_L3.npy", mmap_mode="r")
    want = json.loads((PX.OUT / "read_PT.json").read_text())["miou"]["P"]
    par = parents()

    def cms(pred_at):
        cm = {k: np.zeros((n, n), np.int64) for k, n in NCLS.items()}
        for i in range(0, len(m)):
            t, p = np.asarray(truth[i]), np.asarray(m[pred_at(i)])
            L = t > 0
            for k, n in NCLS.items():
                cm[k] += np.bincount((par[k][t[L]].astype(np.int64) - 1) * n + par[k][p[L]] - 1, minlength=n * n).reshape(n, n)
        return {f"L{k}": score(c) for k, c in cm.items()}
    got, ctl = cms(lambda i: i), cms(lambda i: i - 1)
    t3 = np.asarray(truth[:200])
    L = t3 > 0
    t1, t2, t3 = par[1][t3][L], par[2][t3][L], t3[L]
    perfect = float(R.valid3(t1, t2, t3).mean())
    wrong2 = t2.copy()
    half = np.random.default_rng(0).permutation(len(t2))[:len(t2) // 2]
    other = np.array([0] + [next(c for c in range(1, 10) if c != k and R.P12[c] != R.P12[k]) for k in range(1, 10)], np.uint8)
    wrong2[half] = other[t2[half]]
    broken = float(R.valid3(t1, wrong2, t3).mean())
    ok = all(abs(got[k] - want[k]) < 1e-9 for k in want) and abs(ctl["L3"] - want["L3"]) > 1 and perfect == 1.0 and abs(broken - 0.5) < 1e-4
    return {"K7": {"ok": ok, "miou": got, "stored": want, "ctrl_one_crop_over": ctl, "true_maps_agree": perfect, "half_L2_moved": broken}}


def k8() -> dict:
    """Plays the rule against made-up scores until it chooses."""
    def play(f, **kw):
        done, order = {}, []
        for _ in range(40):
            r = decide(done, **kw)
            if "choice" in r:
                return r, order
            order.append(r["run"])
            done[r["run"]] = f(*r["run"])
        raise RuntimeError("no choice after 40 runs")
    base = {("all", "unet"): 40, ("all", "upernet"): 38, ("frozen", "upernet"): 30}
    mid = lambda w, d, lr, sch, inp, s: base[w, d] - 3 * abs(math.log(lr / 1e-4) / math.log(5)) + (0.4 if s == 43 else 0)
    a, oa = play(mid)                                                   # a clear winner in the middle: no edge, no close call
    b, ob = play(lambda *k: mid(*k[:2], k[2] / 5, *k[3:]))              # the best at the top end: one more run at 2.5e-3
    # the released setting's seeds 3 points apart: the margin is 3, the two leaders 2 apart both run again, seed 43 turns them
    seedy = lambda w, d, lr, sch, inp, s: mid(w, d, lr, sch, inp, 42) + (3 if s == 43 and d == "unet" and lr == 2e-5 else 0) + (5 if s == 43 and d == "upernet" and lr == 1e-4 and w == "all" else 0)
    c, oc = play(seedy)
    gain = lambda *k: mid(*k) + (2 if k[3] == "halve" else 0) + (2 if k[4] == "ten" else 0)
    d, od = play(gain)
    ctl, _ = play(gain, floor=5.0)
    res = {"middle": a["choice"]["lr"] == 1e-4 and len(oa) == 12, "first_two_are_the_released": oa[:2] == [(*RELEASED, "plateau", "pixels", s) for s in (42, 43)],
           "edge_once": ("all", "unet", 2.5e-3, "plateau", "pixels", 42) in ob and sum(k[2] == 2.5e-3 and k[0] == "all" for k in ob if k[5] == 42 and k[3] == "plateau" and k[4] == "pixels") == 1,
           "close_call": c["choice"]["decoder"] == "upernet" and abs(c["margin"] - 3) < 1e-9 and 2 <= len(c["close"]) <= 3,
           "checks_kept": d["choice"]["schedule"] == "halve" and d["choice"]["input"] == "ten",
           "ctrl_wrong_margin_changes_it": ctl["choice"]["schedule"] == "plateau",
           "save_rule": top_epoch({"1": {"L1": 5, "L3": 1}, "2": {"L1": 4, "L3": 4}, "3": {"L1": 4, "L3": 4}}, {"1": .1, "2": .3, "3": .2}) == 3,
           "fixed_length": [round(fixed_factor(int(x * E)), 6) for x in (0, .5, 1, 10, 18, 21.5, 25)] == [0, .5, 1, 1, 1, .5, 0] and WARM == E,
           "fixed_never_early": 0 < fixed_factor(25 * E - 1) < 1e-3 and fixed_factor(18 * E + 1) < 1 == fixed_factor(18 * E - 1),
           "save_rule_is_not_lowest_loss": top_epoch({"1": {"L3": 1}, "2": {"L3": 2}}, {"1": .1, "2": .3}) == 2}
    return {"K8": {"ok": all(res.values()), **res, "runs": [len(x) for x in (oa, ob, oc, od)]}}


def tiny(tag: str, *args, resume: bool = False, on: str = "cpu") -> dict:
    """One tiny run in its own process and folder; its done.json."""
    import shutil
    import subprocess
    d = OUT / "gate_smoke" / tag                                              # this check's own scratch folder
    if d.exists():
        shutil.rmtree(d)
    env = {**os.environ, "TMFT_OUT": str(d), "OMP_NUM_THREADS": "4"} | ({"CUDA_VISIBLE_DEVICES": ""} if on == "cpu" else {})
    cmd = [sys.executable, __file__, "train", *args, "--smoke", on]
    go = lambda *x: subprocess.run(cmd + list(x), env=env, capture_output=True, text=True)
    if resume:
        z = go("--die-after", "1")
        assert z.returncode == 9, z.stderr[-3000:]
    z = go()
    if z.returncode or (resume and "resumed after epoch 1" not in z.stdout):
        raise SystemExit(f"{tag}: rc {z.returncode}\n{z.stdout[-1000:]}\n{z.stderr[-3000:]}")
    r = json.loads(next((d / "runs").glob("*/done.json")).read_text())
    shutil.rmtree(d)
    return r


def k9() -> dict:
    base = ("--way", "all", "--decoder", "unet", "--lr", "1e-4", "--seed")
    out = {"whole": tiny("whole", *base, "42"), "resumed": tiny("resumed", *base, "42", resume=True), "ctrl": tiny("ctrl", *base, "43")}
    gap = lambda k: max(abs(out["whole"]["hist"][e] - out[k]["hist"][e]) for e in out["whole"]["hist"])
    return {"K9": {"ok": gap("resumed") < 1e-5 < gap("ctrl"), "loss_difference": gap("resumed"), "ctrl_other_seed": gap("ctrl"),
                   "same_weights": out["whole"]["last_weights_sha256"] == out["resumed"]["last_weights_sha256"],
                   "main_memory_GB": max(x["main_memory_GB"] for x in out.values()), "with_files_GB": max(x["main_memory_peak_with_files_GB"] for x in out.values())}}


def k10() -> dict:
    runs = {"frozen, UPerNet": ("--way", "frozen", "--decoder", "upernet", "--schedule", "fixed"),
            "trained, UPerNet, released schedule, ten bands": ("--way", "all", "--decoder", "upernet", "--schedule", "halve", "--input", "ten"),
            "trained, U-Net, tokens": ("--way", "all", "--decoder", "unet", "--input", "tokens")}
    out = {k: tiny(f"k10_{i}", *v, "--lr", "1e-4", on="gpu") for i, (k, v) in enumerate(runs.items())}
    moved = {k: x["encoder_moved"] for k, x in out.items()}
    return {"K10": {"ok": list(moved.values()) == [False, True, True] and all(math.isfinite(x["best"]["ce"]) for x in out.values()), "encoder_moved": moved,
                    "main_memory_GB": max(x["main_memory_GB"] for x in out.values()), "with_files_GB": max(x["main_memory_peak_with_files_GB"] for x in out.values())}}


def cmd_gate(a) -> int:
    import torch
    torch.set_num_threads(4)
    want = a.only.split(",") if a.only else ["K1", "K3", "K4", "K7", "K8", "K9", "K10"]
    f = OUT / "gate.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    if res.get("code_sha256") != CODE:
        res = {}
    D = Data("pixels") if {"K1", "K4"} & set(want) else None
    for k in want:
        t = time.time()
        r = {"K1": lambda: k1_k2(D), "K3": k3, "K4": lambda: k4_k6(D), "K7": k7, "K8": k8, "K9": k9, "K10": k10}[k]()
        res |= r
        print(json.dumps(r, default=str), f"{time.time() - t:.0f} s, main memory {rss()} GB", flush=True)
    names = [f"K{i}" for i in range(1, 11)]
    res |= {"when": now(), "code_sha256": CODE, "ok": all(res.get(k, {}).get("ok") for k in names)}
    put(f, json.loads(json.dumps(res, default=str)))
    print("gate", "PASS" if res["ok"] else "not passed: " + ", ".join(k for k in names if not res.get(k, {}).get("ok")))
    return 0 if all(res[k]["ok"] for k in names if k in res) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tokens"), sub.add_parser("next")
    sub.add_parser("gate").add_argument("--only", help="K1 (with K2), K3, K4 (with K5, K6), K7, K8, K9, K10")
    p = sub.add_parser("train")
    p.add_argument("--way", choices=("all", "frozen"), required=True)
    p.add_argument("--decoder", choices=("unet", "upernet"), required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--schedule", choices=("plateau", "halve", "fixed"), default="plateau")
    p.add_argument("--input", choices=("pixels", "ten", "tokens", "rebuilt"), default="pixels")
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", choices=("cpu", "gpu"), help="2 epochs of 2 steps of 2 crops")
    p.add_argument("--repeat", action="store_true", help="a chosen run trained again for the weights it did not store")
    p.add_argument("--die-after", type=int, default=0)
    p.add_argument("--expect-gpu", default="TITAN V")
    a = ap.parse_args()
    return {"tokens": cmd_tokens, "gate": cmd_gate, "train": cmd_train, "next": cmd_next}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
