#!/usr/bin/env python
"""Paper C: do our map codes cost accuracy where classes would do? One new arm on MM-5B, beside terramind_ft_linear.py's:

    O_lin   our pretrained decoder, every weight trained, one linear layer per level on the last layer's 196 image tokens, naming classes  (there)
    O_code  the same, but each linear layer names one of our 4,375 map codes, and the frozen map tokenizer draws the map                   (new, here)
    S       our own way: adapters, one map token after another, 8 votes                                                                    (stored)
O_lin - O_code is what naming codes costs, O_code - S the rest. The rule was written before any run (plan, Section 24).
A code's class is read by a vote of 8 draws, as in S. Few draws cost accuracy and O_lin has none, so O_lin - O_code is also read with 32.

    gate                                    CPU  P1-P9, each with a control that must fail
    cost    --expect-gpu CARD               20 steps on training crops, half against full precision, maps drawn a second; nothing saved or scored
    arm                                     CPU  the next run, the choice, or why the arm waits
    train   --lr X --seed S --expect-gpu CARD            (--smoke gpu|cpu)
    predict --run R --save score|loss --expect-gpu CARD  the test crops, for the chosen runs of the finished arm; needs codes/GO_TEST
    count, read                             CPU  (--stand-in: a rehearsal on stored runs, in a folder of its own)
P1 the loop is terramind_ft.py's: with classes as targets it ends at O_lin's weights, bit for bit (control: codes as targets)
P2 a crop's stored codes draw that crop's own labels, in all eight orientations (controls: another orientation's, another crop's)
P3 the loss equals the sum by hand, and a cell without a label changes nothing (control: every cell weighted alike)
P4 the map tokenizer draws the stored test maps again (control: the next crop's)
P5 planted probabilities come back as shares of the draws, a seed repeats them, further draws are new, the vote is our own reader's (control: another seed)
P6 the order of the runs, and test maps only for the chosen runs of the finished arm after an O_lin near O (control: the answers change)
P7 every sentence comes out of planted numbers and is true of thousands of random intervals (control: another case's)
P8 a run stopped after an epoch and resumed ends at the same weights (control: the other seed)
P9 the maps written for reading are the ones that were scored during training, the vote of 32 is of the 8 draws and 24 more (controls: another crop's; the vote of 8)
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

_B = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
OUT = Path(os.environ.get("TMFT_CODES_OUT", str(_B / "codes")))
os.environ["TMFT_SAME_OUT"] = os.environ.get("TMFT_CODES_LINEAR", str(_B / "linear"))      # O_lin's folder: only read here
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np                                                                    # noqa: E402
import terramind_ft_linear as L                                                       # noqa: E402

S = L.S
CODE = hashlib.sha256(Path(__file__).read_bytes() + L.CODE.encode()).hexdigest()
LV, G, N, DRAWS, MORE = (1, 2, 3), 196, 4375, 8, 3                                     # MORE: further draws of 8, for the vote of 32 at L3
TINY = 400                                                                            # a tiny run reads 5 selection crops; the shuffle needs 3 or more
NAME, SEARCH, SAVES, READS = "ours_codes_lr{:g}_s{}", "SEARCH", L.SAVES, ("vote", "best")


# ------------------------------------------------------------------------------------------------------- the network
def network(TF, seed: int, target: str = "codes", pretrained: bool = True):
    """O_lin's network. To name codes, each of its linear layers has 4,375 outputs."""
    import torch
    m = TF.build("tokens", "linear", LV, seed, pretrained)
    if target == "codes":
        torch.manual_seed(seed)
        m.levels = torch.nn.ModuleDict({f"L{k}": L.linear()(N) for k in LV})
    return m


def scores(m, f) -> dict:
    """level -> (B, 4375, 196): every image token's scores over the codes."""
    return {int(k[1]): h.cells(f).flatten(2) for k, h in m.levels.items()}


# ---------------------------------------------------------------------------------------------------- codes and maps
class Codes:
    """view -> its three stored maps as codes: what our own way was trained to write."""

    def __init__(self, tok):
        self.x = {}
        for k in LV:
            d = tok / f"MAP_b4375_224_L{k}"
            self.x[k] = np.load(d / "tokens.npy")
            if self.x[k].shape[1:] != (G,) or int(self.x[k].max()) >= N:
                raise SystemExit(f"{d}: not {G} codes below {N} a map")

    def __call__(self, views, k: int) -> np.ndarray:
        return self.x[k][np.asarray(views)].astype(np.int64)


class Maps:
    """The frozen map tokenizer: a level's codes (n, 196) -> its class maps (n, 224, 224), the way our own way's codes were drawn
    (mm5b_root.decode_chunk). The unlabelled class is never drawn."""

    def __init__(self, dev: str, batch: int = 0):
        import mm5b_checks as MC
        import mm5b_root as MR
        from eo.maps import frozen
        self.tok, self.dev = frozen.load(MR.ARM_12, dev), dev
        self.batch, self.assign = batch or self.tok.batch, {k: MC.palette_assign(f"L{k}") for k in LV}

    def __call__(self, codes, k: int):
        import torch
        from eo.maps import decode as D
        from eo.maps.tokenizers import run_fixed
        x, out = torch.as_tensor(codes).to(self.dev).long().reshape(-1, 14, 14), []
        for i in range(0, len(x), 32):
            y = run_fixed(self.tok.decode, x[i:i + 32], self.batch)
            out.append(D.apply_rule(D.to_native(D.logit_scores(y, self.assign[k]), 224), 0, self.tok.frozen["rule"], self.tok.output).to(torch.uint8))
        return torch.cat(out)

    def vote(self, codes, k: int):
        """(n, 8 or 32, 196) -> (n, 224, 224): that many maps a crop, then each pixel's most frequent class."""
        import torch
        return torch.cat([majority(self(c, k).view(len(c), -1, 224, 224), S_NCLS[k]) for c in codes.split(8)])


S_NCLS = {1: 4, 2: 9, 3: 18}                                                          # classes a level, terramind_ft.py's


def majority(x, n: int):
    """(B, draws, H, W) classes from 1 to n -> each pixel's most frequent one, the lower class on a tie (consistency_step6_read.vote)."""
    import torch
    c = torch.stack([(x == k).sum(1) for k in range(1, n + 1)], 1)
    return ((c * 64 - torch.arange(n, device=x.device).view(1, -1, 1, 1)).argmax(1) + 1).to(torch.uint8)


def drawn(q, k: int, batch: int, seed: int, more: int = 0):
    """(B, 4375, 196) scores -> (B, 8, 196) codes drawn from them, every cell and level apart. The same seed draws the same; `more` gives 8 new ones."""
    import torch
    g = torch.Generator(q.device).manual_seed((seed * 10 + k) * 10_000 + batch + more * 10_000_000)
    p = q.float().softmax(1).transpose(1, 2).reshape(-1, q.shape[1])
    return torch.multinomial(p, DRAWS, replacement=True, generator=g).view(len(q), q.shape[2], DRAWS).transpose(1, 2)


def labelled(y):
    """(B, 224, 224) labels, 0 = unlabelled -> (B, 196) labelled pixels of each cell."""
    return (y > 0).reshape(len(y), 14, 16, 14, 16).sum((2, 4)).reshape(len(y), G).float()


def code_loss(o: dict, t: dict, w) -> dict:
    """level -> the sum over the cells of cross-entropy times labelled pixels. A cell without a label weighs nothing."""
    import torch.nn.functional as F
    return {k: (F.cross_entropy(q.float(), t[k], reduction="none") * w).sum() for k, q in o.items()}


def confusion(p, y, par: dict, k: int) -> np.ndarray:
    """On the labelled pixels, rows the truth: maps p and L3 labels y, both (n, 224, 224)."""
    import torch
    c = S_NCLS[k]
    cm = torch.zeros(c * c, dtype=torch.long, device=y.device)
    for i in range(0, len(y), 64):
        t = par[k][y[i:i + 64].long()]
        cm += torch.bincount((t[t > 0] - 1) * c + p[i:i + 64][t > 0].long() - 1, minlength=c * c)
    return cm.reshape(c, c).cpu().numpy()


def sweep(TF, m, D, views, images, dev: str, bs: int, seed: int, vote: bool = False, codes=None, many: bool = False) -> dict:
    """One pass without training. Every level's best codes (n, 196); with `vote` 8 drawn ones a cell (n, 8, 196); with `many` 24 further ones at L3
    (n, 24, 196); with `codes` the labels and each level's loss per labelled pixel."""
    import torch
    m.eval()
    best, eight, s, n, ys, further = {k: [] for k in LV}, {k: [] for k in LV}, dict.fromkeys(LV, 0.0), 0.0, [], []
    batches = D.batches(views, images, bs=bs) if codes else ((torch.from_numpy(np.stack([D.image(v) for v in images[i:i + bs]])), None) for i in range(0, len(images), bs))
    with torch.no_grad():
        for i, (x, y) in enumerate(batches):
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                o = scores(m, TF.forward(m, x.to(dev), "tokens"))
            if not all(bool(torch.isfinite(q).all()) for q in o.values()):
                raise SystemExit("non-finite scores")
            for k, q in o.items():
                best[k].append(q.float().argmax(1))
                if vote:
                    eight[k].append(drawn(q, k, i, seed))
            if many:
                further.append(torch.cat([drawn(o[3], 3, i, seed, j) for j in range(1, MORE + 1)], 1))
            if codes:
                y, b = y.to(dev), views[i * bs:(i + 1) * bs]
                w = labelled(y)
                n += float(w.sum())
                for k, v in code_loss(o, {k: torch.from_numpy(codes(b, k)).to(dev) for k in LV}, w).items():
                    s[k] += float(v)
                ys.append(y)
    cat = lambda z: {k: torch.cat(v) for k, v in z.items()}
    return {"best": cat(best)} | ({"vote": cat(eight)} if vote else {}) | ({"further": torch.cat(further)} if many else {}) | ({"loss": {f"L{k}": v / n for k, v in s.items()}, "y": torch.cat(ys)} if codes else {})


# ---------------------------------------------------------------------------------------------------------- the runs
def gated() -> None:
    g = json.loads((OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the checks have not passed on this version")


def linear_arm() -> dict:
    """O_lin's choice, if this arm may run at all: finished, and near O on the selection crops, so that its rate was not searched."""
    r = L.state()
    if "choice" not in r or r["searched"]:
        raise SystemExit("WAITS: " + ("the linear layers' arm is not finished" if "run" in r or not r else "the linear layers did not come out near UPerNet on the selection crops"))
    runs = [L.NAME.format(r["choice"], s) for s in r["seeds"]]
    at = [L.selection(json.loads((S.OUT / "runs" / n / "done.json").read_text())) for n in runs]
    return {"runs": runs, "selection": tuple(np.mean(at, 0).tolist())}


def finished() -> dict:
    """(rate, seed) -> the vote's score on the selection crops at the best-scoring save: the mean over the levels, and L3's."""
    out = {}
    for p in sorted((OUT / "runs").glob("ours_codes_lr*_s*/done.json")):
        d = json.loads(p.read_text())
        if d["cfg"]["smoke"]:
            continue
        if not d["diverged"] and not (d["reread_ok"] and d["wrong_image_ok"] and d["top_ok"]):
            raise SystemExit(f"STOP {d['run']}: its saved weights or its wrong-image control failed")
        q = {} if d["diverged"] else d["vote"]["score"]
        out[d["cfg"]["lr"], d["cfg"]["seed"]] = (float(np.mean(list(q.values()))), q["L3"]) if q else (0.0, 0.0)
    return out


def state() -> dict:
    """Section 23's rule with O_lin in O's place: two seeds at its rate; far behind it, the rate is searched if that is allowed."""
    r = L.rule(finished(), linear_arm()["selection"], (OUT / SEARCH).exists())
    return {("below_O_lin_on_selection" if k == "below_O_on_selection" else k): v for k, v in r.items()}


def chosen() -> list:
    r = state()
    if "choice" not in r:
        raise SystemExit("the arm is not finished")
    return [NAME.format(r["choice"], s) for s in r["seeds"]]


def cmd_arm(a) -> int:
    r = state()
    print(f"--lr {r['run'][0]:g} --seed {r['run'][1]}" if "run" in r else "CHOICE " + json.dumps(r | {"runs": chosen()}) if "choice" in r else "SEARCH NEEDED " + json.dumps(r))
    return 0


def cmd_train(a) -> int:
    """terramind_ft.py's loop with its fixed schedule: the same crops, order, turns, optimizer, clipping, half precision, resume and saves. New are the
    target and how a save is scored: the best code at every epoch, and at the end the vote at both saves. `--target classes` is P1's."""
    import torch
    import torch.nn.functional as F
    if not a.smoke:
        gated()
        r = state()
        if (a.lr, a.seed) != tuple(r.get("run", ())) and not (OUT / "runs" / NAME.format(a.lr, a.seed)).exists():
            raise SystemExit(f"not the rule's next run: {r}")
    TF = L.swap()
    dev = "cpu" if a.smoke == "cpu" else "cuda"
    gpu = "cpu" if dev == "cpu" else TF.PX.card(a.expect_gpu)
    rd = OUT / "runs" / (NAME.format(a.lr, a.seed) + ("_smoke" if a.smoke else ""))
    rd.mkdir(parents=True, exist_ok=True)
    if (rd / "done.json").exists():
        print("done already")
        return 0
    D, C, tr = TF.Data("tokens"), Codes(TF.PX.TOK), TF.PX.e6_dataset("train", a.seed)
    par = {k: torch.from_numpy(v.astype(np.int64)).to(dev) for k, v in TF.parents().items()}
    val = np.sort(D.v.view[D.v.split == "val"].to_numpy())
    recorded = json.loads(TF.RECORDED[a.seed].read_text())["views"] if a.seed in TF.RECORDED else {}
    m = network(TF, a.seed, a.target)
    init, enc0 = TF.PX.net_hash(m), TF.PX.net_hash(m.encoder)
    m.to(dev)
    par_ = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(par_, lr=a.lr, weight_decay=TF.WD)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    amp = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda")
    Z = {"epoch": 0, "hist": {}, "level_loss": {}, "miou": {}, "train_loss": {}, "best": None, "top": None, "skipped": 0, "views": {}, "seconds": 0.0}
    ck, bestf = rd / "last.pt", lambda e: rd / f"best_e{e}.pt"
    cfg = {"lr": a.lr, "seed": a.seed, "smoke": a.smoke, "target": a.target, "decoder": "linear layers naming map codes", "input": "tokens", "levels": list(LV), "added_by": CODE}
    if ck.exists():
        z = torch.load(ck, map_location=dev, weights_only=False)
        if z["init"] != init or z["code"] != CODE or z["cfg"] != cfg:
            raise SystemExit("last.pt is another init's, setting's or version's")
        m.load_state_dict(z["model"]), opt.load_state_dict(z["opt"]), scaler.load_state_dict(z["scaler"])
        Z = z["Z"]
        del z
        print(f"resumed after epoch {Z['epoch']}", flush=True)
    n_ep, n_steps, bs = (2, 2, 2) if a.smoke else (TF.EPOCHS["fixed"], TF.E, TF.BATCH)
    if a.smoke:
        val = val[::TINY]
    warm = 1 if a.smoke else TF.WARM
    factor = lambda step: step / warm if step < warm else TF.fixed_factor(step)
    draw = Maps(dev, 2 if dev == "cpu" else 0) if a.target == "codes" else None

    def evaluate(images=None, vote=False):
        """The selection loss (mean over the levels), each level's, and the scores by the best code (and by the vote)."""
        if a.target == "classes":                                             # P1 compares weights only
            return 0.0, {"L3": 0.0}, {"best": {"L3": 0.0}}
        r = sweep(TF, m, D, val, images, dev, bs, a.seed, vote, C)
        if vote:                                                              # one level's 14,304 maps at a time
            cv = {f"L{k}": TF.score(confusion(draw.vote(r["vote"][k], k), r["y"], par, k)) for k in LV}
        cb = {f"L{k}": TF.score(confusion(draw(r["best"][k], k), r["y"], par, k)) for k in LV}
        return float(np.mean(list(r["loss"].values()))), r["loss"], {"best": cb} | ({"vote": cv} if vote else {})

    bad, diverged = 0, None
    while Z["epoch"] < n_ep and not diverged:
        e, t0 = Z["epoch"], time.time()
        views = np.asarray([tr.view_at(i, e) for i in range(TF.E * TF.BATCH)], np.int64)
        Z["views"][e] = hashlib.sha256(views.tobytes()).hexdigest()
        if str(e) in recorded and recorded[str(e)] != Z["views"][e]:
            raise SystemExit(f"epoch {e}: not the views our own seed-{a.seed} run saw")
        torch.manual_seed(1000 * a.seed + e)                                  # dropout: the same after a resume
        m.train()
        tot = cnt = 0.0
        for j, (x, y) in enumerate(D.batches(views[:n_steps * bs], bs=bs)):
            f = factor((e * n_steps if a.smoke else e * TF.E) + j)
            for g in opt.param_groups:
                g["lr"] = a.lr * f
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True).long()
            with amp():
                ft = TF.forward(m, x, "tokens")
                o = TF.heads(m, ft) if a.target == "classes" else scores(m, ft)
            if a.target == "classes":
                loss = sum(F.cross_entropy(q.float(), par[int(k[1])][y], ignore_index=0) for k, q in o.items()) / len(o)
            else:
                w, b = labelled(y), views[j * bs:(j + 1) * bs]
                loss = sum(code_loss(o, {k: torch.from_numpy(C(b, k)).to(dev) for k in LV}, w).values()) / (len(o) * w.sum())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(par_, TF.CLIP))
            scaler.step(opt)
            scaler.update()
            v = float(loss.detach())
            Z["skipped"] += int(not math.isfinite(gn))
            bad = 0 if math.isfinite(v) and math.isfinite(gn) else bad + 1
            if math.isfinite(v):
                tot, cnt = tot + v, cnt + 1
            if bad >= 30:
                diverged = {"epoch": e, "step": j}
                break
        if diverged:
            break
        ce, lev, mi = evaluate()
        Z["epoch"] = ep = e + 1
        Z["hist"][ep], Z["level_loss"][ep], Z["train_loss"][ep], Z["miou"][ep] = ce, lev, tot / max(cnt, 1), mi["best"]
        if not math.isfinite(ce):
            diverged = {"epoch": e, "step": "selection"}
            break
        if Z["best"] is None or ce < Z["best"]["ce"]:
            Z["best"] = {"epoch": ep, "ce": ce, "level_loss": lev, "miou": mi["best"]}
        Z["top"] = TF.top_epoch(Z["miou"], Z["hist"])
        if ep in (Z["best"]["epoch"], Z["top"]):
            torch.save(m.state_dict(), bestf(ep))
        Z["seconds"] += time.time() - t0
        print(f"epoch {ep}: train {Z['train_loss'][ep]:.4f} selection {ce:.4f} best code mIoU " + " ".join(f"{k} {v:.1f}" for k, v in mi["best"].items())
              + f" lowest loss e{Z['best']['epoch']} best score e{Z['top']} lr x{f:.3f} skipped {Z['skipped']} {time.time() - t0:.0f} s, main memory {TF.own()} GB", flush=True)
        if a.smoke or ep % TF.SAVE_EVERY == 0:
            torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "Z": Z, "init": init, "code": CODE, "cfg": cfg}, rd / "last.tmp")
            os.replace(rd / "last.tmp", ck)
            for p in rd.glob("best_e*.pt"):                                   # only the bests this save no longer needs
                if p not in (bestf(Z["best"]["epoch"]), bestf(Z["top"])):
                    p.unlink()
        if a.die_after == ep:
            os._exit(9)
    r = {"run": rd.name, "cfg": cfg, "when": TF.now(), "gpu": gpu, "init_sha256": init, "code_sha256": CODE, "loop_code_sha256": TF.CODE, "diverged": diverged,
         "last_weights_sha256": TF.PX.net_hash(m) if a.smoke else None, "last_encoder_sha256": TF.PX.net_hash(m.encoder) if a.smoke else None, "encoder_moved": TF.PX.net_hash(m.encoder) != enc0,
         "wd": TF.WD, "clip": TF.CLIP, "selection_crops": len(val)}
    if not diverged:
        import consistency_step6_read as R
        other, seen = val[R.derangement(len(val), 0)], {}
        for name, ep in (("best", Z["best"]["epoch"]), ("top", Z["top"])):
            if ep not in seen:
                m.load_state_dict(torch.load(bestf(ep), map_location=dev))
                ce, _, mi = evaluate(vote=True)
                seen[ep] = ce, mi, evaluate(images=other)[2]["best"]
            ce, mi, wrong = seen[ep]
            r |= {f"{name}_file": bestf(ep).name, f"{name}_sha256": TF.sha(bestf(ep)), f"{name}_reread": {"ce": ce, **mi}, f"{name}_wrong_image_miou": wrong}
            r.setdefault("vote", {})["score" if name == "top" else "loss"] = mi.get("vote")
        full = lambda q: r[f"{q}_reread"]["best"]
        r |= {"reread_ok": abs(r["best_reread"]["ce"] - Z["best"]["ce"]) < 1e-3, "wrong_image_ok": r["best_wrong_image_miou"]["L3"] < 0.5 * full("best")["L3"],
              "top_ok": max(abs(full("top")[k] - Z["miou"][Z["top"]][k]) for k in full("top")) < 0.1 and r["top_wrong_image_miou"]["L3"] < 0.5 * full("top")["L3"]}
    r |= {"main_memory_GB": TF.own(), "card_memory_GB": None if dev == "cpu" else round(torch.cuda.max_memory_reserved() / 2 ** 30, 2), **Z}
    TF.put(rd / "done.json", r)
    for p in rd.glob("best_e*.pt"):                                           # this run's own earlier bests
        if not diverged and p.name not in (r["best_file"], r["top_file"]):
            p.unlink()
    if ck.exists() and not a.smoke:
        ck.unlink()                                                           # our own optimizer state, no longer needed
    print(json.dumps({q: r.get(q) for q in ("run", "diverged", "vote", "wrong_image_ok", "reread_ok", "top_ok", "seconds")}), flush=True)
    return 0


def cmd_cost(a) -> int:
    """20 steps on training crops, the features in half and in full precision, and how fast maps are drawn. Nothing is saved or scored."""
    import torch
    TF = L.swap()
    gpu = TF.PX.card(a.expect_gpu)
    D, C, m = TF.Data("tokens"), Codes(TF.PX.TOK), network(TF, 42).cuda().train()
    v = np.sort(D.v.view[D.v.split == "train"].to_numpy())[::97][:640]
    opt, sc, t, loss, skipped = torch.optim.AdamW(m.parameters(), lr=2e-5, weight_decay=TF.WD), torch.amp.GradScaler("cuda"), [], [], 0
    for i, (x, y) in enumerate(D.batches(v)):
        torch.cuda.synchronize()
        t0 = time.time()
        x, w = x.cuda(), labelled(y.cuda())
        with torch.autocast("cuda", dtype=torch.float16):
            o = scores(m, TF.forward(m, x, "tokens"))
        q = sum(code_loss(o, {k: torch.from_numpy(C(v[i * 32:(i + 1) * 32], k)).cuda() for k in LV}, w).values()) / (3 * w.sum())
        opt.zero_grad(set_to_none=True)
        sc.scale(q).backward()
        sc.unscale_(opt)
        skipped += not math.isfinite(float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)))
        sc.step(opt), sc.update()
        loss.append(float(q.detach()))
        torch.cuda.synchronize()
        t.append(time.time() - t0)
    m.eval()
    x = next(D.batches(v[:32]))[0].cuda()
    with torch.no_grad():
        full = TF.forward(m, x, "tokens")
        with torch.autocast("cuda", dtype=torch.float16):
            half = TF.forward(m, x, "tokens")
    e = [float((p.float() - q.float()).norm() / p.float().norm()) for p, q in zip(full, half)]
    draw, z = Maps("cuda"), C(v[:512], 3)
    draw(z[:32], 3)
    t0 = time.time()
    draw(z, 3).cpu()
    rate, step = len(z) / (time.time() - t0), float(np.median(t[5:]))
    peak = torch.cuda.max_memory_reserved() / 2 ** 30
    r = {"when": TF.now(), "gpu": gpu, "seconds_a_step": step, "maps_a_second": rate, "peak_GB": round(peak, 2), "loss": [loss[0], loss[-1]], "steps_skipped": skipped, "half_against_full_precision": max(e),
         "ok": all(map(math.isfinite, loss[5:] + e)) and max(e) < 0.05 and peak < 11.3, "code_sha256": CODE}
    maps = 25 * 3 * 1788 + 2 * 3 * 1788 * 10                                          # the best code at every epoch; at the end both saves: best, vote of 8, another crop's
    r["hours_for_25_epochs"] = round((25 * step * (316 + 56 / 3) + maps / rate) / 3600, 2)      # a pass without training takes about a third of a step
    TF.put(OUT / f"cost_{a.expect_gpu.replace(' ', '')}.json", r)
    print(json.dumps(r, indent=1))
    return 0 if r["ok"] else 1


# ----------------------------------------------------------------------------------------------------- maps and counts
def cmd_predict(a) -> int:
    """The best code's map, the vote of 8 and the best code's from another crop's tokens; at the best-scoring save also L3's vote of 32, the 8 draws and
    24 more. `--smoke` is P9's: a smoke run's selection crops."""
    import torch
    import consistency_step6_read as R
    TF = L.swap()
    dev = "cpu" if a.smoke == "cpu" else "cuda"
    if not a.smoke:
        gated()
        if a.run not in chosen() or not (OUT / "GO_TEST").exists():
            raise SystemExit("test maps are written for the chosen runs of the finished arm only, and need GO_TEST")
    if dev == "cuda":
        TF.PX.card(a.expect_gpu)
    rd = OUT / "runs" / a.run
    d = json.loads((rd / "done.json").read_text())
    out, name = rd / f"maps_{'val' if a.smoke else 'test'}_{a.save}", {"score": "top", "loss": "best"}[a.save]
    if (out / "metadata.json").exists():
        print("done already")
        return 0
    out.mkdir(exist_ok=True)
    if TF.sha(rd / d[f"{name}_file"]) != d[f"{name}_sha256"]:
        raise SystemExit("the saved weights are not the run's")
    m = network(TF, d["cfg"]["seed"], pretrained=False)
    m.load_state_dict(torch.load(rd / d[f"{name}_file"], map_location="cpu", weights_only=True))
    m.to(dev).eval()
    D = TF.Data("tokens")
    v = np.sort(D.v.view[D.v.split == ("val" if a.smoke else "test")].to_numpy())
    v = v[::TINY] if a.smoke else v
    draw, bs, t0 = Maps(dev, 2 if dev == "cpu" else 0), 2 if a.smoke else 32, time.time()
    many = a.save == "score"
    x = sweep(TF, m, D, v, v, dev, bs, d["cfg"]["seed"], vote=True, many=many)
    w = sweep(TF, m, D, v, v[R.derangement(len(v), 0)], dev, bs, d["cfg"]["seed"])["best"]
    all32 = {"many_L3": torch.cat([x["vote"][3], x["further"]], 1)} if many else {}
    np.savez(out / "codes.npz", **{f"{n}_L{k}": q[k].cpu().numpy().astype(np.uint16) for n, q in (("best", x["best"]), ("vote", x["vote"]), ("wrong", w)) for k in LV},
             **{n: q.cpu().numpy().astype(np.uint16) for n, q in all32.items()})
    for n, q in all32.items():
        np.save(out / f"{n}.npy", draw.vote(q, 3).cpu().numpy())
    for k in LV:
        for n, q in (("best", draw(x["best"][k], k)), ("vote", draw.vote(x["vote"][k], k)), ("wrong", draw(w[k], k))):
            np.save(out / f"{n}_L{k}.npy", q.cpu().numpy())
    TF.put(out / "metadata.json", {"when": TF.now(), "gpu": a.expect_gpu, "run": a.run, "save": a.save, "n": len(v), "seconds": time.time() - t0, "weights_sha256": d[f"{name}_sha256"], "code_sha256": CODE,
                                   "views_sha256": hashlib.sha256(v.astype(np.int64).tobytes()).hexdigest(), "maps_sha256": {p.stem: TF.sha(p) for p in sorted(out.glob("*_L*.npy"))}})
    print(f"{a.run}, {a.save}: {len(v)} crops in {time.time() - t0:.0f} s", flush=True)
    return 0


def contradicting(maps, truth, scene, n: int) -> np.ndarray:
    """Section 21's counts per scene: pixels with a level wrong, contradicting among them; with L3 wrong, contradicting among them."""
    import terramind_ft_among_wrong as AW
    z = np.zeros((n, 4))
    for i in range(len(scene)):
        w, x, w3 = AW.masks(maps(i), np.asarray(truth[i]))
        z[scene[i]] += (w.sum(), (w & x).sum(), w3.sum(), (w3 & x).sum())
    return z


def two_kinds(m3, truth, scene, n: int) -> np.ndarray:
    """m3(i) -> crop i's L3 map. Per scene its L3 confusions on the wholly labelled 160 m cells and on the partly labelled ones: (2, n, 18, 18)."""
    q = S_NCLS[3]
    z = np.zeros((2, n, q, q))
    for i in range(len(scene)):
        t = np.asarray(truth[i])
        on = t > 0
        full = (on.reshape(14, 16, 14, 16).sum((1, 3)) == 256).repeat(16, 0).repeat(16, 1)
        for j, k in enumerate((on & full, on & ~full)):
            z[j, scene[i]] += np.bincount((t[k].astype(np.int64) - 1) * q + np.asarray(m3(i))[k] - 1, minlength=q * q).reshape(q, q)
    return z


def cmd_count(a) -> int:
    """This arm's counts by the frozen reader's functions, Section 21's for this arm and for our own way with each level alone, and L3 on the two kinds
    of cells for this arm, for its vote of 32 and for the linear layers that name classes."""
    import terramind_ft_read as RD
    R = RD.R
    v = R.test_views()
    scene, names = R.scene_index(v, np.arange(len(v)))
    truth, sig = np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r"), R.derangement(len(v), 0)
    (OUT / "counts").mkdir(parents=True, exist_ok=True)

    def put(f: Path, maps, whole: bool) -> None:
        if not (f.exists() and str(np.load(f)["code"]) == CODE):
            maps, z = RD.cached(maps), {}
            if whole:
                z = RD.tally(maps, truth, scene, len(names), sig) | {"kinds": two_kinds(lambda i: maps(i)[2], truth, scene, len(names))}
                if not np.array_equal(z["kinds"].sum(0), z["cm3"]):
                    raise SystemExit(f"{f.stem}: the two kinds of cells do not add up to all of them")
            np.savez(f, code=CODE, bad=contradicting(maps, truth, scene, len(names)), **z)
            print("counted", f.stem, flush=True)
    for n in chosen():
        for sv in SAVES:
            for way in (*READS, "wrong"):
                q = [np.load(OUT / "runs" / n / f"maps_test_{sv}" / f"{way}_L{k}.npy", mmap_mode="r") for k in LV]
                put(OUT / "counts" / f"{n}@{sv}__{way}.npz", lambda i, q=q: tuple(z[i] for z in q), True)
    for o in RD.OURS:
        put(OUT / "counts" / f"{o}__alone.npz", RD.ways(o)["alone"], False)

    def third(f: Path, maps: Path, own=None) -> None:
        if not (f.exists() and str(np.load(f)["code"]) == CODE):
            q = np.load(maps, mmap_mode="r")
            z = two_kinds(lambda i: q[i], truth, scene, len(names))
            if own is not None and not np.array_equal(z.sum(0), own()["cm3"]):
                raise SystemExit(f"{f.stem}: the two kinds of cells do not add up to the linear arm's own count")
            np.savez(f, code=CODE, kinds=z)
            print("counted", f.stem, flush=True)
    for n in chosen():
        third(OUT / "counts" / f"{n}@score__many.npz", OUT / "runs" / n / "maps_test_score" / "many_L3.npy")
    RD.COUNTS = S.OUT / "counts"
    for n in linear_arm()["runs"]:
        for sv in SAVES:
            third(OUT / "counts" / f"{n}@{sv}__kinds.npz", S.OUT / "runs" / n / f"maps_test_{sv}" / "argmax_L3.npy", lambda who=f"{n}@{sv}": RD.load(who, "alone"))
    return 0


# --------------------------------------------------------------------------------------------------------- the words
CODES = {"higher": "Under this recipe, our decoder scores higher at L3 when its linear layers name classes than when they name our map codes, each on its own",
         "lower": "Under this recipe, our decoder scores higher at L3 when its linear layers name our map codes than when they name classes",
         "within the bar": "Under this recipe, naming our map codes instead of classes, each on its own, changes our decoder's L3 score by less than 3 points",
         "not found": "Under this recipe, we did not find a difference at L3 between naming classes and naming our map codes, and one of 3 points or more is not ruled out"}
_C = "Naming its map codes in one pass, trained the way TerraMind was, our decoder scores "
REST = {"higher": _C + "higher at L3 than with our own way", "lower": _C + "lower at L3 than with our own way", "within the bar": _C + "within 3 points of our own way at L3",
        "not found": "We did not find a difference at L3 between naming the map codes in one pass, trained the way TerraMind was, and our own way, and one of 3 points or more is not ruled out"}
BOTH = {"codes": "Only the codes' part clears the bar: when the linear layers name map codes, the lead over our own way does not clear it",
        "below": "Only the codes' part is a gain: when the linear layers name map codes, our decoder scores below our own way",
        "both": "Both parts clear the bar: some of the lead goes when the linear layers name map codes, and some stays",
        "rest": "A lead over our own way is there with map codes too: it clears the bar",
        "neither": "Neither part alone is shown to account for the lead"}
RATED = "the rate of the arm that names map codes was not searched"
CROSS = "that arm ran on the TITAN V and our own way on A100s, so the difference also includes any effect of the card"
PAIRS = ("classes minus codes", "codes minus our own way", "classes minus our own way")
OFF = "no finding (the interval is off 0, but within a seed gap)"
HEADS = {"fewer": "The three levels contradict each other less when the linear layers name our map codes than when they name classes",
         "more": "The three levels contradict each other more when the linear layers name our map codes than when they name classes",
         "no difference found": "We found no difference between naming our map codes and naming classes in how often the three levels contradict each other",
         OFF: f"Naming our map codes against naming classes, contradictions: {OFF}"}
WRITE = {"fewer": "Named in one pass, our map codes contradict each other less across the levels than our own way's maps, each level alone",
         "more": "Named in one pass, our map codes contradict each other more across the levels than our own way's maps, each level alone",
         "no difference found": "We found no difference in contradictions between our map codes named in one pass and our own way's maps, each level alone",
         OFF: f"Our map codes named in one pass against our own way's maps, each level alone, contradictions: {OFF}"}

KINDS = ("wholly labelled cells", "partly labelled cells")
WHITE = {"both": "The cost of the codes is there in wholly labelled cells too, so white in the cell itself is not the whole reason",
         "partly": "We found the cost of the codes in partly labelled cells only, where white was drawn before coding; whether white is the reason is not tested",
         "wholly": "We found the cost of the codes in wholly labelled cells only, so white in the cell itself is not the reason",
         "none": "Neither kind of cell alone shows the cost of the codes"}
UNSURE = "; in {} a cost of 3 points or more is not ruled out"
TRAINING = ". What white did during training, and white in the cells beside it, stay open"
ONE = "Of the vote of 8 and each cell's best code, the codes' part clears the bar only with {}: {}"
WHERE = "where the codes cost (a description, it decides nothing)"


def white(D: dict) -> str:
    """D: kind of cell -> classes minus codes at L3 there. A cost is an interval above 0 that is also larger than the seed gaps."""
    up = [D[k]["ci"][0] > 0 and D[k]["over_gaps"] for k in KINDS]
    k = {(True, True): "both", (False, True): "partly", (True, False): "wholly", (False, False): "none"}[tuple(up)]
    open_ = [n for n, u in zip(KINDS, up) if not u and D[n]["ci"][1] >= S.BAR]
    return WHITE[k] + (UNSURE.format(" and in ".join(open_)) if open_ else "") + TRAINING


def where(clears: dict, D: dict) -> str:
    """white()'s sentence, for the readings (the vote of 8, the best code) in which the codes' part clears the bar on all cells; if it is one of the two, it
    says which. In none of them: no cost to explain, and no sentence."""
    t = {w: white(D[w]) for w in READS if clears[w]}
    return either(t["vote"], t["best"]) if len(t) == 2 else "".join(ONE.format({"vote": "the vote", "best": "the best code"}[w], x) for w, x in t.items())


def two_saves(best: str, low: str) -> str:
    """where()'s sentence for both saves; it may stand at one of them only."""
    if best and low:
        return S.both(best, low)
    no = "the codes' part does not clear the bar"
    return f"{best} (best-scoring save; at the lowest-loss save {no})" if best else f"{low} (lowest-loss save; at the best-scoring save {no})" if low else ""


def either(vote: str, best: str, many: str = None) -> str:
    """The vote's words; the best code's and the vote of 32's beside them where they differ."""
    return vote + (f". With each cell's best code instead of the vote: {best}" if best != vote else "") + (f". With a vote of 32 instead of 8: {many}" if many not in (None, vote) else "")


def parts(D: dict) -> tuple:
    """Both parts in points, and which of them clears the bar."""
    a, b, t = (D[n]["miou3"] for n in PAIRS)
    x, y = S.size(a), S.size(b)
    k = {(True, "higher"): "both", (True, "lower"): "below", (False, "higher"): "rest"}.get((x == "higher", y), "codes" if x == "higher" else "neither")
    head = "" if S.size(t) == "higher" else "The linear layers' lead over our own way does not clear the bar here, so the parts have no whole to explain. "
    return head + f"Of {t['difference']:+.1f} points at L3 over our own way, {a['difference']:+.1f} are the codes' part and {b['difference']:+.1f} the rest. ", BOTH[k]


def one_save(m: dict, RD, searched: bool) -> dict:
    """m: arm -> terramind_ft_read.mean's; "lin", "own", and this arm by the vote ("vote") and by the best code ("best"); "many", if there, by L3's vote of 32."""
    D = {w: {n: {k: RD.compare(m[x], m[y], k) for k in S.KEYS} for n, (x, y) in zip(PAIRS, (("lin", w), (w, "own"), ("lin", "own")))} for w in READS}
    note = "" if searched else RATED
    one, own = L.aside(note), L.aside(note, CROSS)
    say = lambda f: either(f(D["vote"]), f(D["best"]))
    (p, k), (q, j) = parts(D["vote"]), parts(D["best"])
    x = RD.compare(m["lin"], m["many"], "miou3") if "many" in m else None
    first, up = lambda c: S.say(CODES, c), lambda c: S.size(c) == "higher"
    v = D["vote"][PAIRS[0]]["miou3"]
    other = f". With a vote of 32 instead of 8, the codes' part is {x['difference']:+.1f} points and {'clears' if up(x) else 'does not clear'} the bar" if x and up(x) != up(v) else ""
    w = {"codes against classes": either(first(v), first(D["best"][PAIRS[0]]["miou3"]), first(x) if x else None) + one, "the rest": say(lambda d: S.say(REST, d[PAIRS[1]]["miou3"])) + own,
         "both parts": p + (k if k == j else f"{k}. With each cell's best code instead of the vote: {q}{j}") + other + own,
         "levels fit the tree, classes against codes": say(lambda d: S.fits_tree(d[PAIRS[0]]["agree"], RD)) + one, "levels fit the tree, codes against our separate maps": say(lambda d: S.fits_tree(d[PAIRS[1]]["agree"], RD)) + own}
    return {"differences": D, "classes minus codes, vote of 32": x, "clears": {r: up(D[r][PAIRS[0]]["miou3"]) for r in READS}, "words": w}


def contradictions(bad: dict, W, searched: bool) -> dict:
    """bad: arm -> seed -> Section 21's counts. Of the pixels where L3 is wrong, the share whose levels contradict the tree."""
    import terramind_ft_among_wrong as AW
    share = {k: AW.averaged(lambda s, b=b: [(b[s][:, 3], b[s][:, 2])], W) for k, b in bad.items()}
    wrong = {k: float(np.mean([z[:, 0].sum() for z in b.values()])) for k, b in bad.items()}
    note, out = "" if searched else RATED, {}
    for name, other, T, tail in (("codes against classes", "lin", HEADS, L.aside(note)), ("codes against our own way, each level alone", "own", WRITE, L.aside(note, CROSS))):
        c = {w: AW.RD.compare(share[w], share[other], "x") for w in READS}
        t = {w: T[AW.word(x)] + AW.noted(x, (wrong[w], wrong[other])) for w, x in c.items()}
        out[name] = {"words": either(t["vote"], t["best"]) + tail, "difference": c, "size": {w: AW.size(x) for w, x in c.items()}}
    return out


# ---------------------------------------------------------------------------------------------------------- the read
def cmd_read(a) -> int:
    gated()
    import terramind_ft as TF
    import terramind_ft_among_wrong as AW
    import terramind_ft_read as RD
    q, runs, lin = state(), chosen(), linear_arm()["runs"]
    done = {n: json.loads((f / "runs" / n / "done.json").read_text()) for f, ns in ((OUT, runs), (S.OUT, lin)) for n in ns}
    seeds = {done[n]["cfg"]["seed"]: done[n]["views"] for n in lin}
    bad = [n for n, d in done.items() if d["views"] != seeds.get(d["cfg"]["seed"], d["views"]) or "TITAN V" not in d["gpu"]]
    bad += [n for n in runs if (done[n]["cfg"].get("target"), done[n]["cfg"].get("added_by")) != ("codes", CODE) and not a.stand_in]
    if bad or seeds[42] == seeds[43]:
        raise SystemExit(f"the read is invalid: other crops, another card or other targets: {bad}")
    W = RD.R.boot_weights(RD.SCENES)

    def stats(who: str, f: Path, way: str = "alone") -> dict:
        RD.COUNTS = f / "counts"
        return RD.stats(RD.load(who, way), W)

    def mine(who: str, way: str) -> tuple:
        z = dict(np.load(OUT / "counts" / f"{who}__{way}.npz"))
        if str(z.pop("code")) != CODE:
            raise SystemExit(f"{who} {way}: counted by another version")
        b, two = z.pop("bad"), z.pop("kinds", None)
        return (RD.stats(z, W) if z else None), b, two

    def kinds(name: str) -> np.ndarray:
        x = np.load(OUT / "counts" / f"{name}.npz")
        if str(x["code"]) != CODE:
            raise SystemExit(f"{name}: counted by another version")
        return x["kinds"]

    def there(two: list) -> dict:
        """L3's score on each kind of cell, over the seeds."""
        return {k: RD.mean([{"miou3": tuple(np.asarray(v) * 100 for v in RD.R.miou_stat(x[j], W))} for x in two]) for j, k in enumerate(KINDS)}
    zl, out, con = dict(np.load(S.OUT / "among_wrong" / "among_wrong.npz")), {}, {}
    if str(zl["code"]) != AW.CODE or zl["o"].tolist() != lin[:2]:
        raise SystemExit("the read is invalid: the linear layers' contradictions were counted by another version or for other runs")
    for sv in SAVES:
        st = {w: [mine(f"{n}@{sv}", w) for n in runs] for w in (*READS, "wrong")}
        wrong = {n: x[0]["miou3"][0] / max(y[0]["miou3"][0], 1e-9) for n, x, y in zip(runs, st["wrong"], st["best"])}
        if max(wrong.values()) >= 0.5:
            raise SystemExit(f"the read is invalid: another crop's tokens read too well: {wrong}")
        m = {w: RD.mean([x[0] for x in st[w]]) for w in READS} | {"lin": RD.mean([stats(f"{n}@{sv}", S.OUT) for n in lin]), "own": RD.mean([stats(o, S.BASE) for o in RD.OURS])}
        if sv == "score":
            m["many"] = RD.mean([{"miou3": tuple(np.asarray(v) * 100 for v in RD.R.miou_stat(kinds(f"{n}@{sv}__many").sum(0), W))} for n in runs])
        out[sv] = one_save(m, RD, q["searched"]) | {"seeds": {k: {x: v[x]["seeds"] for x in S.KEYS if x in v} for k, v in m.items()}, "another_crop_share": wrong}
        b = {w: dict(zip(AW.SEEDS, (x[1] for x in st[w]))) for w in READS}
        b |= {"lin": {s: zl[f"O|{sv}|{s}"] for s in AW.SEEDS}, "own": {s: mine(o, "alone")[1] for s, o in zip(AW.SEEDS, RD.OURS)}}
        con[sv] = contradictions(b, W, q["searched"])
        z = [kinds(f"{n}@{sv}__kinds") for n in lin]
        c = there(z)
        out[sv]["kinds"] = {w: {k: RD.compare(c[k], v[k], "miou3") for k in KINDS} for w in READS for v in [there([x[2] for x in st[w]])]}
        out[sv]["share of the labelled pixels in partly labelled cells, %"] = 100 * float(z[0][1].sum() / z[0].sum())
        out[sv]["where"] = where(out[sv]["clears"], out[sv]["kinds"])
    words = {k: S.both(x, out["loss"]["words"][k]) for k, x in out["score"]["words"].items()}
    if two_saves(out["score"]["where"], out["loss"]["where"]):
        words[WHERE] = two_saves(out["score"]["where"], out["loss"]["where"]) + L.aside("" if q["searched"] else RATED)
    words |= {f"contradictions where L3 is wrong, {k}": S.both(x["words"], con["loss"][k]["words"]) for k, x in con["score"].items()}
    if max(len(runs), len(lin)) > 2:
        words["seeds"] = "Contradictions use two seeds (42 and 43), the scores every seed that was trained"
    TF.put(OUT / "read.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "runs": {"codes": runs, "lin": lin}, "words": words, "rate": q, "saves": out, "contradictions": con, "stand_in": a.stand_in})
    name = lambda s: "Best-scoring" if s == "score" else "Lowest-loss"
    md = [f"# Our map codes against classes, on one linear layer per level ({TF.now()}; MM-5B's 3,389 test crops, a further look at them)", ""] + [f"- **{k}:** {x}" for k, x in words.items()]
    for w in READS:
        md += S.beside({s: {"differences": r["differences"][w]} for s, r in out.items()}, PAIRS, f", {'vote of 8' if w == 'vote' else 'best code'}")
    x, v = out["score"]["classes minus codes, vote of 32"], out["score"]["differences"]["vote"][PAIRS[0]]["miou3"]
    md += [f"- *L3, {PAIRS[0]}, vote of 32, best-scoring save:* {L.points(x)}, largest seed gap {x['largest_seed_gap']:.1f}; the codes read {x['ours']:.1f} with 32 draws and {v['ours']:.1f} with 8, the classes {x['terramind']:.1f}"]
    md += [f"- *contradictions where L3 is wrong, {k}, {'vote of 8' if w == 'vote' else 'best code'}, {name(s).lower()} save:* {x['size'][w]}" for s in SAVES for k, x in con[s].items() for w in READS]
    md += [f"- *rate:* {q['choice']:g}, seeds {q['seeds']}, tried {sorted(q['tried'])}, " + ("searched" if q["searched"] else "not searched") + "; on the selection crops the two seeds at 1e-4 read below the linear layers that name classes by "
           + " and ".join(f"{x:.1f} points ({k})" for k, x in q["below_O_lin_on_selection"].items()), S.HEAD_TEST]
    title = {"lin": "O_lin, classes", "vote": "O_code, map codes, vote of 8", "best": "O_code, map codes, best code", "own": "S, our own way, each level alone, vote of 8"}
    row = lambda s: " | ".join(" / ".join(f"{z:.{3 if k == 'agree' else 1}f}" for z in s[k]) for k in S.KEYS)
    for sv, r in out.items():
        md += ["", f"## {name(sv)} save, seed by seed", "", "| | L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % |", "|---" * 7 + "|"] + [f"| {title[k]} | {row(r['seeds'][k])} |" for k in title]
        md += ["", f"Classes minus codes at L3 on each kind of cell ({r['share of the labelled pixels in partly labelled cells, %']:.0f}% of the labelled pixels lie in partly labelled cells; each kind has its own mix of classes, so the two do not average to the number on all cells):", ""]
        md += [f"- {k}, {'vote of 8' if w == 'vote' else 'best code'}: classes {c['terramind']:.1f}, codes {c['ours']:.1f}, difference {L.points(c)}, largest seed gap {c['largest_seed_gap']:.1f}" for w in READS for k, c in r["kinds"][w].items()]
        for w in READS:
            for n, x in r["differences"][w].items():
                md += ["", f"**{n}, {'vote of 8' if w == 'vote' else 'best code'}**: " + "; ".join(f"{k} {c['difference']:+.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}], seed gap {c['largest_seed_gap']:.3f}" for k, c in x.items())]
    (OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# --------------------------------------------------------------------------------------------------------- the gate
def p2() -> dict:
    """Two training crops in each of the eight orientations, three levels: of the 300 best labelled ones, the two with the most classes."""
    import torch
    import terramind_ft as TF
    D, C, draw = TF.Data("tokens"), Codes(TF.PX.TOK), Maps("cpu", 4)
    v = D.v[D.v.split == "train"]
    first = v[v.k == 0].sort_values("labelled", ascending=False).iloc[:300]
    first = first.iloc[np.argsort([-len(np.unique(D.label(x))) for x in first.view], kind="stable")[:2]]
    of = lambda r, k: int(v[(v.sample_idx == r.sample_idx) & (v.y0 == r.y0) & (v.x0 == r.x0) & (v.k == k)].view.iloc[0])
    views = np.array([[of(r, k) for k in range(8)] for r in first.itertuples()])
    par, right, turned, other = TF.parents(), [], [], []
    y = np.stack([[D.label(x) for x in w] for w in views])
    for lv in LV:
        p = draw(C(views.ravel(), lv), lv).numpy().reshape(2, 8, 224, 224)
        t = par[lv][y]
        hit = lambda a, b: float((a == b)[b > 0].mean())
        right += [hit(p[i, k], t[i, k]) for i in range(2) for k in range(8)]
        turned += [hit(p[i, k], t[i, (k + 1) % 8]) for i in range(2) for k in range(8)]
        other += [hit(p[i, k], t[1 - i, k]) for i in range(2) for k in range(8)]
    return {"ok": min(right) > 0.85, "ctrl": max(np.mean(turned), np.mean(other)) < 0.75 and min(right) > max(np.mean(turned), np.mean(other)), "own labels, the least right": min(right), "mean": float(np.mean(right)),
            "the next orientation's, mean": float(np.mean(turned)), "the other crop's, mean": float(np.mean(other))}


def p3() -> dict:
    import torch
    z = np.random.default_rng(0)
    share = z.random((2, 14, 14))                                                     # cells labelled to very different degrees
    y = (z.random((2, 224, 224)) < share.repeat(16, 1).repeat(16, 2)).astype(np.int64) * z.integers(1, 19, (2, 224, 224))
    y[0, :16, :16] = 0                                                                # one cell without a label
    y[1, 16:32, 16:32] = 0
    y[1, 16, 16] = 3                                                                  # one with a single labelled pixel
    q, t = {k: z.normal(size=(2, 7, G)).astype(np.float32) for k in LV}, {k: z.integers(0, 7, (2, G)) for k in LV}
    for k in LV:                                                                      # and a loss that falls with the share, so that the weights matter
        np.put_along_axis(q[k], t[k][:, None], np.take_along_axis(q[k], t[k][:, None], 1) + 4 * share.reshape(2, 1, G).astype(np.float32), 1)
    w = labelled(torch.from_numpy(y))
    f = lambda q_: {k: float(v) for k, v in code_loss({k: torch.from_numpy(v) for k, v in q_.items()}, {k: torch.from_numpy(v) for k, v in t.items()}, w).items()}

    def by_hand(k, weight=lambda n: n):
        s = 0.0
        for b in range(2):
            for c in range(G):
                n = int((y[b, 16 * (c // 14):16 * (c // 14) + 16, 16 * (c % 14):16 * (c % 14) + 16] > 0).sum())
                s += weight(n) * (math.log(sum(math.exp(float(x)) for x in q[k][b, :, c])) - float(q[k][b, t[k][b, c], c]))
        return s
    got, near = f(q), lambda a, b: abs(a - b) < 1e-3 * abs(b)
    void, seen = ({k: v.copy() for k, v in q.items()} for _ in range(2))
    for k in LV:
        void[k][0, 0, 0] += 9.0
        seen[k][1, 0, 15] += 9.0                                                      # row 1, column 1: the cell with one labelled pixel
    ok = {"by hand": all(near(got[k], by_hand(k)) for k in LV), "no label, no effect": f(void) == got, "one labelled pixel counts": all(f(seen)[k] != got[k] for k in LV), "the weights": float(w.sum()) == int((y > 0).sum())}
    return {"ok": all(ok.values()), "ctrl": not any(near(got[k] / float(w.sum()), by_hand(k, lambda n: float(n > 0)) / float((w > 0).sum())) for k in LV), "failed": [k for k, v in ok.items() if not v]}


def p4() -> dict:
    import consistency_step6_read as R
    v, i, draw = R.test_views(), np.arange(0, 3389, 173)[:16], Maps("cpu")
    same, nxt = [], []
    for k in LV:
        p = draw(np.load(R.TOK / f"MAP_b4375_224_L{k}" / "tokens.npy", mmap_mode="r")[v.view.values[i]], k).numpy()
        old = np.load(R.OUT / "maps" / "floor" / f"L{k}.npy", mmap_mode="r")[i]
        same.append(float((p == old).mean()))
        nxt.append(float((p == np.roll(old, 1, 0)).mean()))
    return {"ok": min(same) > 0.9999, "ctrl": max(nxt) < 0.9, "pixels equal to the stored maps": same, "to the next crop's": nxt}


def p5() -> dict:
    import torch
    import consistency_step6_read as R
    q = torch.full((4, N, G), -30.0)
    q[:, 7], q[:, 100], q[:, 4000] = (math.log(x) for x in (0.5, 0.3, 0.2))
    d = drawn(q, 3, 0, 42)
    share = [float((d == c).float().mean()) for c in (7, 100, 4000)]
    z = np.random.default_rng(0)
    ok = {"shares": max(abs(s - x) for s, x in zip(share, (0.5, 0.3, 0.2))) < 0.02, "shape": tuple(d.shape) == (4, DRAWS, G), "a seed repeats": torch.equal(d, drawn(q, 3, 0, 42)),
          "levels, batches apart": not torch.equal(d, drawn(q, 2, 0, 42)) and not torch.equal(d, drawn(q, 3, 1, 42))}
    g = [drawn(q, 3, 0, 42, j) for j in range(MORE + 1)]
    ok["further draws are new, and a seed repeats them"] = torch.equal(g[0], d) and not any(torch.equal(g[i], g[j]) for i in range(4) for j in range(i)) and torch.equal(g[2], drawn(q, 3, 0, 42, 2)) and len(g) * DRAWS == 32
    for k in LV:
        for n_ in (DRAWS, 32):
            x = z.integers(1, min(S_NCLS[k], 5) + 1, (3, n_, 64, 64)).astype(np.uint8)            # few classes: many ties
            ok[f"the vote of {n_}, L{k}"] = np.array_equal(majority(torch.from_numpy(x), S_NCLS[k]).numpy(), np.stack([R.vote(c, S_NCLS[k]) for c in x]))
    sharp = torch.full((1, N, G), -30.0)
    sharp[0, torch.arange(G) * 3, torch.arange(G)] = 30.0
    ok["one sure code is always drawn"] = bool((drawn(sharp, 1, 0, 42) == torch.arange(G) * 3).all())
    return {"ok": all(ok.values()), "ctrl": not torch.equal(d, drawn(q, 3, 0, 43)), "failed": [k for k, v in ok.items() if not v], "shares": share}


def p6() -> dict:
    import tempfile
    global OUT
    keep, got = (OUT, S.OUT), {}
    row = lambda name, lr, s, v, **kw: (name.format(lr, s), {"run": name.format(lr, s), "cfg": {"lr": lr, "seed": s, "smoke": None}, "diverged": None, "reread_ok": True, "wrong_image_ok": True, "top_ok": True, "top": 1,
                                                              "miou": {"1": dict(zip(("L1", "L2", "L3"), v))}, "vote": {"score": dict(zip(("L1", "L2", "L3"), v))}} | kw)
    lin = lambda v: [row(L.NAME, 1e-4, s, v) for s in (42, 43)]
    code = lambda *x: [row(NAME, lr, s, v) for lr, s, v in x]
    near, far = (70, 55, 34), (60, 45, 24)                                            # O reads 54.9 in the mean and 33.9 at L3
    two = lambda v: ((1e-4, 42, v), (1e-4, 43, v))
    more = ((2e-5, 42, (50, 35, 20)), (5e-4, 42, (68, 52, 32)), (2.5e-3, 42, (40, 30, 15)), (5e-4, 43, (68, 52, 32)))
    cases = {"linear one run short": (lin(near)[:1], code(*two(near)), False), "linear far from UPerNet": (lin(far), code(*two(near)), False), "nothing yet": (lin(near), [], False), "one run short": (lin(near), code(*two(near)[:1]), False),
             "finished": (lin(near), code(*two(near)), False), "behind, not allowed": (lin(near), code(*two(far)), False), "behind at L3 alone": (lin(near), code(*two((72, 57, 30))), False),
             "a search under way": (lin(near), code(*two(far)), True), "searched": (lin(near), code(*two(far), *more), True), "a failed control": (lin(near), [(n, d | {"top_ok": False}) for n, d in code(*two(near))], False)}

    def ask(f):
        try:
            return f()
        except SystemExit as e:
            return "stops: " + str(e)[:5]
    try:
        for case, (a_, b_, search) in cases.items():
            with tempfile.TemporaryDirectory() as t:
                OUT, S.OUT = Path(t) / "codes", Path(t) / "linear"
                for folder, runs in ((S.OUT, a_), (OUT, b_)):
                    for n, d in runs:
                        (folder / "runs" / n).mkdir(parents=True)
                        (folder / "runs" / n / "done.json").write_text(json.dumps(d))
                OUT.mkdir(exist_ok=True)
                if search:
                    (OUT / SEARCH).write_text("")
                r = ask(state)
                got[case] = [r if isinstance(r, str) else r.get("run") or ("choice" if "choice" in r else "needs a search"), ask(chosen)]
    finally:
        OUT, S.OUT = keep
    names = [NAME.format(1e-4, s) for s in (42, 43)]
    want = {"linear one run short": ["stops: WAITS"] * 2, "linear far from UPerNet": ["stops: WAITS"] * 2, "nothing yet": [(1e-4, 42), "stops: the a"], "one run short": [(1e-4, 43), "stops: the a"], "finished": ["choice", names],
            "behind, not allowed": ["needs a search", "stops: the a"], "behind at L3 alone": ["needs a search", "stops: the a"], "a search under way": [(2e-5, 42), "stops: the a"], "searched": ["choice", [NAME.format(5e-4, s) for s in (42, 43)]],
            "a failed control": ["stops: STOP "] * 2}
    return {"ok": got == want, "ctrl": got["one run short"] != got["finished"] and got["a search under way"] != got["searched"], "failed": {k: got[k] for k in want if got[k] != want[k]}}


def p7() -> dict:
    import terramind_ft_among_wrong as AW
    import terramind_ft_read as RD
    n, z = 1000, np.random.default_rng(0)
    e = {k: z.normal(0, 0.8, n) for k in ("lin", "vote", "best", "own", "many")}

    def arm(k, l3, gap=0.4, agree=0.9, wide=1.0):
        q = lambda v, w: {"point": float(np.mean(v)), "reps": np.mean(v) + w * e[k], "seeds": [float(x) for x in v]}
        return {x: q([l3 - gap / 2, l3 + gap / 2], wide) for x in S.KEYS if x != "agree"} | {"agree": q([agree, agree], 0.002)}

    def play(vote, best=None, li=33.0, s=23.6, searched=False, agree=(0.90, 0.95), many=None, **kw):
        m = {"lin": arm("lin", li, agree=0.95, **kw), "vote": arm("vote", vote, agree=agree[0], **kw), "best": arm("best", vote if best is None else best, agree=agree[1], **kw), "own": arm("own", s, agree=0.80)}
        return list(one_save(m | ({"many": {"miou3": arm("many", many, **kw)["miou3"]}} if many else {}), RD, searched)["words"].values())
    seed, beside = ", but within a seed gap: not a finding", ". With each cell's best code instead of the vote: "
    note, cross = f" ({RATED})", f" ({RATED}; {CROSS})"
    got = {"codes cost nothing": play(32.8), "codes cost all": play(24.0), "half": play(28.4), "below our way": play(18.0), "neither": play(28.4, gap=6.0), "codes ahead": play(38.0), "wide": play(32.5, wide=4.0),
           "the readings differ": play(28.0, 32.9), "searched": play(24.0, searched=True), "no whole": play(23.9, li=24.1),
           "32 draws, other words": play(28.0, many=31.5), "32 draws, the same words": play(28.0, many=28.6), "32 draws find a cost": play(31.0, many=27.5)}
    want = {"codes cost nothing": (CODES["within the bar"], REST["higher"], "rest"), "codes cost all": (CODES["higher"], REST["within the bar"], "codes"), "half": (CODES["higher"], REST["higher"], "both"),
            "below our way": (CODES["higher"], REST["lower"], "below"), "neither": (CODES["higher"] + seed, REST["higher"] + seed, "neither"), "codes ahead": (CODES["lower"], REST["higher"], "rest"),
            "wide": (CODES["not found"], REST["higher"], "rest"), "no whole": (CODES["within the bar"], REST["within the bar"], "neither")}
    ok = {k: got[k][0] == w[0] + note and got[k][1] == w[1] + cross and got[k][2].endswith(BOTH[w[2]] + cross) and beside not in "".join(got[k][:3]) for k, w in want.items()}
    ok["searched"] = got["searched"][0] == CODES["higher"] and got["searched"][1] == f"{REST['within the bar']} ({CROSS})" and RATED not in "".join(got["searched"])
    ok["the readings differ"] = got["the readings differ"][0] == CODES["higher"] + beside + CODES["within the bar"] + note and got["the readings differ"][1] == REST["higher"] + cross \
        and got["the readings differ"][2] == f"Of +9.4 points at L3 over our own way, +5.0 are the codes' part and +4.4 the rest. {BOTH['both']}{beside}Of +9.4 points at L3 over our own way, +0.1 are the codes' part and +9.3 the rest. {BOTH['rest']}{cross}"
    with32 = ". With a vote of 32 instead of 8"
    ok["the vote of 32"] = got["32 draws, other words"][0] == f"{CODES['higher']}{with32}: {CODES['not found']}{note}" and got["32 draws, other words"][2].endswith(f"{BOTH['both']}{with32}, the codes' part is +1.5 points and does not clear the bar{cross}") \
        and got["32 draws find a cost"][0] == f"{CODES['not found']}{with32}: {CODES['higher']}{note}" and got["32 draws find a cost"][2].endswith(f"{BOTH['rest']}{with32}, the codes' part is +5.5 points and clears the bar{cross}") \
        and got["32 draws, the same words"] == play(28.0) and not any(with32 in x for k, g in got.items() for x in g if k not in ("32 draws, other words", "32 draws find a cost")) \
        and not any(with32 in got[k][i] for k in ("32 draws, other words", "32 draws find a cost") for i in (1, 3, 4))
    ok["no whole is said"] = all(g[2].startswith("The linear layers' lead over our own way does not") == (k == "no whole") for k, g in got.items())
    ok["agreement"] = got["half"][3] == f"more consistent{beside}as consistent{note}" and got["half"][4] == f"more consistent{cross}"
    texts = [*CODES.values(), *REST.values(), *BOTH.values(), *HEADS.values(), *WRITE.values(), *WHITE.values()]
    ok["all sentences differ"] = len(set(texts)) == len(texts) == 4 + 4 + 5 + 4 + 4 + 4
    ok["no sentence claims more than its reading"] = all((" less" in t) == (w == "fewer") and (" more" in t) == (w == "more") for T in (HEADS, WRITE) for w, t in T.items())

    def true(d, lo, hi, gap, T):
        t = S.say(T, {"difference": d, "ci": [lo, hi], "largest_seed_gap": gap, "over_gaps": abs(d) > gap})
        far = max(abs(lo), abs(hi)) >= 3 or gap >= 3
        if t in (T["not found"], T["within the bar"]):
            return lo <= 0 <= hi and far == (t == T["not found"])
        return not lo <= 0 <= hi and t.startswith(T["higher" if d > 0 else "lower"]) and ("not a finding" in t) == (abs(d) < 3 or abs(d) <= gap)
    y = np.random.default_rng(1)
    draw = [(d, d - a, d + b, g) for d, a, b, g in zip(y.normal(0, 4, 4000), y.exponential(2.5, 4000), y.exponential(2.5, 4000), y.exponential(1.5, 4000))]
    ok["4,000 random intervals, every sentence true"] = all(true(*q, T) for q in draw for T in (CODES, REST))
    c = lambda d, lo, hi, g: {"difference": d, "ci": [lo, hi], "largest_seed_gap": g, "over_gaps": abs(d) > g}

    def together(p, q):
        t = parts({k: {"miou3": v} for k, v in zip(PAIRS, (p, q, c(p["difference"] + q["difference"], 5, 12, 0.5)))})[1]
        up, on, un = S.size(p) == "higher", S.size(q) == "higher", S.size(q) == "lower"
        return [t == BOTH[k] for k in ("both", "rest", "below", "codes", "neither")] == [up and on, on and not up, up and un, up and not on and not un, not up and not on]
    ok["both parts, 2,000 random pairs"] = all(together(c(*p), c(*q)) for p, q in zip(draw[:2000], draw[2000:]))
    # the two kinds of cells: planted intervals, and planted maps counted by hand
    k = lambda lo, hi, over=True: {"ci": [lo, hi], "over_gaps": over}
    say = {"both": (k(1, 5), k(2, 6)), "partly": (k(-1, 2), k(2, 6)), "wholly": (k(1, 5), k(-1, 2)), "none": (k(-1, 2), k(-2, 2))}
    in_ = lambda *v: white(dict(zip(KINDS, v)))
    ok["where the codes cost"] = all(in_(*v) == WHITE[n] + TRAINING for n, v in say.items()) and len(set(WHITE.values())) == 4 \
        and in_(k(-1, 3), k(2, 6)) == in_(k(1, 5, False), k(2, 6)) == WHITE["partly"] + "; in wholly labelled cells a cost of 3 points or more is not ruled out" + TRAINING \
        and "in wholly labelled cells and in partly labelled cells a cost" in in_(k(-1, 4), k(-1, 5))
    two, P_, B_ = {"vote": dict(zip(KINDS, say["partly"])), "best": dict(zip(KINDS, say["both"]))}, WHITE["partly"] + TRAINING, WHITE["both"] + TRAINING
    at = lambda v, b: where({"vote": v, "best": b}, two)
    ok["no cost, no sentence on where"] = at(False, False) == "" and at(True, False) == ONE.format("the vote", P_) and at(True, True) == P_ + beside + B_ and at(False, True) == ONE.format("the best code", B_) \
        and two_saves("", "") == "" and two_saves("a", "a") == "a" and "at the lowest-loss save the codes' part does not" in two_saves("a", "") and "at the best-scoring save the codes' part does not" in two_saves("", "a")
    clear = lambda v: one_save({"lin": arm("lin", 33.0), "vote": arm("vote", v), "best": arm("best", 32.8), "own": arm("own", 23.6)}, RD, False)["clears"]
    ok["which readings clear the bar"] = clear(28.0) == {"vote": True, "best": False} and clear(32.0) == {"vote": False, "best": False}
    share = z.random((3, 14, 14)) < 0.5                                               # half of the cells lose one pixel's label or more
    y3 = z.integers(1, 19, (3, 224, 224)).astype(np.uint8)
    gone = (z.random((3, 224, 224)) < 0.3) & share.repeat(16, 1).repeat(16, 2)
    y3[gone] = 0
    p3_ = z.integers(1, 19, (3, 224, 224)).astype(np.uint8)
    got2, hand = two_kinds(lambda i: p3_[i], y3, [0, 1, 0], 2), np.zeros((2, 2, 18, 18))
    for i, s in enumerate((0, 1, 0)):
        for r_ in range(14):
            for c_ in range(14):
                cell = (slice(16 * r_, 16 * r_ + 16), slice(16 * c_, 16 * c_ + 16))
                for yy, pp in zip(y3[i][cell].ravel(), p3_[i][cell].ravel()):
                    if yy:
                        hand[int((y3[i][cell] == 0).any()), s, yy - 1, pp - 1] += 1
    ok["the two kinds counted by hand"] = np.array_equal(got2, hand) and hand[0].sum() > 0 and hand[1].sum() > 0 and not np.array_equal(got2[::-1], hand)
    # contradictions: planted counts of 25 scenes, L3 wrong on 1,000 pixels each, a set share of them contradicting
    W = RD.R.boot_weights(RD.SCENES)
    b = lambda sh, wr=1000.0: {s: np.stack([np.full(RD.SCENES, wr * 1.2), np.full(RD.SCENES, wr * sh), np.full(RD.SCENES, wr), wr * (sh + 0.002 * i) * np.ones(RD.SCENES)], 1) for i, s in enumerate(AW.SEEDS)}
    r = contradictions({"vote": b(.30), "best": b(.10), "lin": b(.10), "own": b(.36)}, W, True)
    ok["contradictions"] = r["codes against classes"]["words"].startswith(HEADS["more"]) and beside + HEADS["no difference found"] in r["codes against classes"]["words"] \
        and r["codes against our own way, each level alone"]["words"].startswith(WRITE["fewer"]) and CROSS in r["codes against our own way, each level alone"]["words"]
    return {"ok": all(ok.values()), "ctrl": got["codes cost nothing"][:3] != got["codes cost all"][:3], "failed": [k for k, v in ok.items() if not v], "got": got["half"], "contradictions": {k: v["words"] for k, v in r.items()}}


def tiny(tag: str, script: str, *args, resume: bool = False, look: bool = False) -> dict:
    """Two epochs of two steps on the CPU, in this gate's own scratch folder; `look` also writes the selection maps of both saves (P9)."""
    import shutil
    import subprocess
    d = OUT / "gate_smoke" / tag
    if d.exists():
        shutil.rmtree(d)
    env = {k: v for k, v in os.environ.items() if k not in ("TMFT_OUT", "TMFT_SAME_OUT", "TMFT_CODES_LINEAR")}
    env |= {"TMFT_CODES_OUT" if script == __file__ else "TMFT_SAME_OUT": str(d), "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""}
    run = lambda *x: subprocess.run([sys.executable, script, *x], env=env, capture_output=True, text=True)
    go = lambda *x: run("train", *args, "--smoke", "cpu", "--expect-gpu", "none", *x)
    if resume:
        z = go("--die-after", "1")
        assert z.returncode == 9, z.stderr[-3000:]
    z = go()
    if z.returncode or (resume and "resumed after epoch 1" not in z.stdout):
        raise SystemExit(f"{tag}: rc {z.returncode}\n{z.stdout[-1000:]}\n{z.stderr[-3000:]}")
    p = next((d / "runs").glob("*/done.json"))
    r = json.loads(p.read_text())
    if look:
        for sv in SAVES:
            z = run("predict", "--run", r["run"], "--save", sv, "--smoke", "cpu", "--expect-gpu", "none")
            if z.returncode:
                raise SystemExit(f"{tag}, maps: {z.stderr[-3000:]}")
        r["maps"] = looked(p.parent, r)
    shutil.rmtree(d)
    return r


def looked(rd: Path, r: dict) -> dict:
    """P9: the scores of the written selection maps against the run's own."""
    import torch
    import terramind_ft as TF
    D = TF.Data("tokens")
    v = np.sort(D.v.view[D.v.split == "val"].to_numpy())[::TINY]
    y, par = torch.from_numpy(np.stack([D.label(x) for x in v])), {k: torch.from_numpy(q.astype(np.int64)) for k, q in TF.parents().items()}
    out = {"n": len(v)}
    for sv, name in (("score", "top"), ("loss", "best")):
        z = {w: {f"L{k}": TF.score(confusion(torch.from_numpy(np.load(rd / f"maps_val_{sv}" / f"{w}_L{k}.npy")), y, par, k)) for k in LV} for w in (*READS, "wrong")}
        out[sv] = {"best": z["best"] == r[f"{name}_reread"]["best"], "vote": z["vote"] == r["vote"][sv], "wrong": z["wrong"] == r[f"{name}_wrong_image_miou"], "another crop's differs": z["wrong"] != z["best"], "scores": z}
    import consistency_step6_read as R
    q, w32, w8 = np.load(rd / "maps_val_score" / "codes.npz"), *(np.load(rd / "maps_val_score" / f"{n}_L3.npy") for n in ("many", "vote"))
    c = q["many_L3"]
    out["32 draws"] = {"8 and 24 more": c.shape == (len(v), 32, G) and np.array_equal(c[:, :DRAWS], q["vote_L3"]) and not any(np.array_equal(c[:, :DRAWS], c[:, DRAWS * j:DRAWS * (j + 1)]) for j in range(1, MORE + 1)),
                       "the first crop's vote": np.array_equal(w32[0], R.vote(Maps("cpu", 2)(c[:1].astype(np.int64), 3).numpy(), S_NCLS[3])), "not the vote of 8": bool((w32 != w8).any())}
    return out


def p1_p8_p9() -> tuple:
    from concurrent.futures import ThreadPoolExecutor
    base = ("--lr", "1e-4", "--seed")
    jobs = {"theirs": (L.__file__, (*base, "42"), {}), "classes": (__file__, (*base, "42", "--target", "classes"), {}), "whole": (__file__, (*base, "42"), {"look": True}), "resumed": (__file__, (*base, "42"), {"resume": True}), "other_seed": (__file__, (*base, "43"), {})}
    with ThreadPoolExecutor(int(os.environ.get("JOBS", 1))) as ex:
        x = {k: v.result() for k, v in {k: ex.submit(tiny, k, f, *g, **kw) for k, (f, g, kw) in jobs.items()}.items()}
    h = {k: v["last_weights_sha256"] for k, v in x.items()}
    fine = all(not v["diverged"] and math.isfinite(v["best"]["ce"]) for v in x.values())
    look = x["whole"]["maps"]
    return ({"ok": h["classes"] == h["theirs"] and x["classes"]["encoder_moved"] and x["whole"]["encoder_moved"], "ctrl": x["whole"]["last_encoder_sha256"] != x["classes"]["last_encoder_sha256"]},
            {"ok": h["whole"] == h["resumed"] and x["whole"]["vote"] == x["resumed"]["vote"] and fine, "ctrl": h["other_seed"] != h["whole"], "main_memory_GB": max(v["main_memory_GB"] for v in x.values())},
            {"ok": all(look[s][w] for s in SAVES for w in ("best", "vote", "wrong")) and look["32 draws"]["8 and 24 more"] and look["32 draws"]["the first crop's vote"],
             "ctrl": all(look[s]["another crop's differs"] for s in SAVES) and look["32 draws"]["not the vote of 8"], "crops": look["n"], "32 draws": look["32 draws"], "scores": look["score"]["scores"]})


def cmd_gate(a) -> int:
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    f = OUT / "gate.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    if res.get("code_sha256") != CODE:
        res = {}
    G_ = {"P2": p2, "P3": p3, "P4": p4, "P5": p5, "P6": p6, "P7": p7, "P1,P8,P9": p1_p8_p9}
    for k in a.only.split("+") if a.only else G_:
        t = time.time()
        r = G_[k]()
        for q, x in zip(k.split(","), r if isinstance(r, tuple) else (r,)):
            res[q] = json.loads(json.dumps(x, default=lambda v: v.item()))            # numpy's truth values as such, never as text
            print(q, json.dumps(res[q]), f"{time.time() - t:.0f} s", flush=True)
    import terramind_ft as TF
    left = [q for k in G_ for q in k.split(",") if not (res.get(q, {}).get("ok") is True and res[q].get("ctrl") is True)]
    OUT.mkdir(parents=True, exist_ok=True)
    TF.put(f, res | {"when": TF.now(), "code_sha256": CODE, "ok": not left})
    print("gate", "PASS" if not left else f"not passed: {', '.join(left)}")
    return 0 if not left else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("gate", "cost", "arm", "train", "predict", "count", "read")}
    for n in ("cost", "train", "predict"):
        p[n].add_argument("--expect-gpu", required=True)
    p["gate"].add_argument("--only", default="", help="P2+P3, ... (P1, P8 and P9 are one: P1,P8,P9)")
    p["train"].add_argument("--lr", type=float, required=True)
    p["train"].add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    p["train"].add_argument("--smoke", choices=("cpu", "gpu"))
    p["train"].add_argument("--target", choices=("codes", "classes"), default="codes", help="classes: P1's, smoke only")
    p["train"].add_argument("--die-after", type=int, default=0)
    p["predict"].add_argument("--run", required=True)
    p["predict"].add_argument("--save", choices=SAVES, required=True)
    p["predict"].add_argument("--smoke", choices=("cpu", "gpu"), help="P9's: a smoke run's selection crops")
    for n in ("count", "read"):
        p[n].add_argument("--stand-in", action="store_true", help="a rehearsal with stored runs; into a folder of its own")
    a = ap.parse_args()
    if a.cmd == "train" and a.target == "classes" and not a.smoke:
        raise SystemExit("classes as targets are a check, not a run: terramind_ft_linear.py is that arm")
    return {"gate": cmd_gate, "cost": cmd_cost, "arm": cmd_arm, "train": cmd_train, "predict": cmd_predict, "count": cmd_count, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
