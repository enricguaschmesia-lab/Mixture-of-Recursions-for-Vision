#!/usr/bin/env python
"""Paper C, two networks under one recipe on MM-5B: do the running averages that the UPerNet heads keep hold a network's score down?

In training a head's normalisation layers use the batch at hand; when the network is scored they use running averages, which can lag behind while
the weights still move. Here a stored network scores the selection crops, renews only those averages on one epoch of its training crops, and scores
again. Nothing is trained, no weight changes and no test crop is read. The rule was written before this code.

    one  --run RUN --expect-gpu NAME [--spoil]      one network, at its best-scoring save -> averages/<run>.json      (mor env, one card)
    read                                            the table and the words, all networks there                        (mor env, CPU)
    test                                            every word on planted numbers, the renewal on a small network      (mor env, CPU)
--spoil: the averages first go back to their starting values. The score must fall by more than 10 points and the renewal must bring it back.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np                                                                    # noqa: E402
import terramind_ft_same_lts4 as L                                                    # noqa: E402  the A100 runs' folder, and the cluster's paths

S = L.S
OUT = S.OUT / "averages"
CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
RISE, STILL, FALL, AGAIN, LAYERS = 2.63, 1.0, 10.0, 0.1, 39                           # 16.1's margin between two rates; the rule's other limits; 13 in each head
TM = [f"terramind_random_lr0.0001_s{s}" for s in (42, 43)]                            # these two decide
BESIDE = ["terramind_random_lr2e-05_s42"] + [f"ours_random_lr0.0001_s{s}" for s in (42, 43)]
TMP = [f"terramind_pretrained_lr2e-05_s{s}" for s in (42, 43)]
CONTROL = TMP + [f"ours_pretrained_lr0.0001_s{s}" for s in (42, 43)]
SPOILED = CONTROL[0]
mean = lambda m: float(np.mean([m[k] for k in ("L1", "L2", "L3")]))


# ------------------------------------------------------------------------------------------------------- the renewal
def averaging(m) -> list:
    import torch
    return [x for x in m.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm)]


def weights_hash(m) -> str:
    h = hashlib.sha256()
    for k, p in sorted(m.named_parameters()):
        h.update(k.encode())
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def in_batches(m, f):
    """f() while the layers use each batch's own statistics. A share of 0 leaves the running averages as they are."""
    layers = averaging(m)
    keep = [(x.momentum, x.running_mean.clone(), x.running_var.clone()) for x in layers]
    for x in layers:
        x.momentum = 0.0
        x.train()
    r = f()
    m.eval()
    for x, (k, a, b) in zip(layers, keep):
        x.momentum = k
        if not ((x.running_mean == a).all() and (x.running_var == b).all()):
            raise SystemExit("scoring by batches moved the running averages")
    return r


def renew(m, batches, run) -> int:
    """Forget the running averages and take the plain mean over `batches`. Everything else stays as when the network is scored."""
    import torch
    m.eval()
    layers = averaging(m)
    keep = [x.momentum for x in layers]
    for x in layers:
        x.reset_running_stats()
        x.momentum = None                                                             # torch: the plain mean of all batches seen
        x.train()
    n = 0
    with torch.no_grad():
        for x in batches:
            run(m, x)
            n += 1
    for x, k in zip(layers, keep):
        x.momentum = k
    m.eval()
    return n


# ------------------------------------------------------------------------------------------------------- one network
def cmd_one(a) -> int:
    L.here()
    done = json.loads((S.OUT / "runs" / a.run / "done.json").read_text())
    cfg, TF = done["cfg"], S.swap(done["cfg"]["net"], done["cfg"]["start"])
    import torch
    out = OUT / f"{a.run}{'__spoiled' if a.spoil else ''}.json"
    if out.exists():
        print("done already")
        return 0
    if TF.CODE != done["code_sha256"]:
        raise SystemExit("another version of the training loop")
    gpu, file = TF.PX.card(a.expect_gpu), S.OUT / "runs" / a.run / done["top_file"]
    if TF.sha(file) != done["top_sha256"]:
        raise SystemExit("the saved weights are not the run's")
    m = TF.build(cfg["input"], cfg["decoder"], cfg["levels"], cfg["seed"], pretrained=False)
    torch.set_float32_matmul_precision("highest")                                     # importing terratorch lowers it
    m.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    m.cuda().eval()
    D, first = TF.Data(cfg["input"]), weights_hash(m)
    par = {k: torch.from_numpy(v.astype(np.int64)).cuda() for k, v in TF.parents().items()}
    val = np.sort(D.v.view[D.v.split == "val"].to_numpy())
    e, tr = done["top"] - 1, TF.PX.e6_dataset("train", cfg["seed"])
    views = np.asarray([tr.view_at(i, e) for i in range(TF.E * TF.BATCH)], np.int64)
    if hashlib.sha256(views.tobytes()).hexdigest() != done["views"][str(e)]:
        raise SystemExit("not the training crops of the epoch that ended with this save")

    def run(m, x):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            return TF.heads(m, TF.forward(m, x.cuda(), cfg["input"]))

    def scored() -> dict:
        """mIoU by level on the selection crops, as the training loop scores."""
        cm = {k: np.zeros((TF.NCLS[int(k[1])],) * 2, np.int64) for k in m.levels}
        for x, y in D.batches(val):
            y = y.cuda().long()
            seen = y > 0
            for k, q in run(m, x).items():
                q, lv = q.float(), int(k[1])
                q[:, 0] = -torch.inf
                c = TF.NCLS[lv]
                cm[k] += torch.bincount((par[lv][y][seen] - 1) * c + q.argmax(1)[seen] - 1, minlength=c * c).reshape(c, c).cpu().numpy()
        return {k: TF.score(c) for k, c in cm.items()}
    r = {"run": a.run, "epoch": done["top"], "gpu": gpu, "when": TF.now(), "code_sha256": CODE, "layers": len(averaging(m)), "stored": done["miou"][str(done["top"])], "before": scored()}
    if a.spoil:
        for x in averaging(m):
            x.reset_running_stats()
        r["spoiled"] = scored()
    else:
        r["by_batch"] = in_batches(m, scored)                                         # printed beside, decides nothing
    r["batches"] = renew(m, (x for x, _ in D.batches(views)), run)
    r |= {"after": scored(), "weights_unchanged": weights_hash(m) == first}
    OUT.mkdir(parents=True, exist_ok=True)
    TF.put(out, r)
    print(json.dumps({k: r[k] for k in ("run", "epoch", "layers", "batches", "weights_unchanged", "stored", "before", "after", "spoiled" if a.spoil else "by_batch")}), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------------------ the read
def valid(r: dict) -> list:
    """What makes one network's numbers unusable."""
    bad = [f"{k}: {r['before'][k]:.2f} is not the stored {r['stored'][k]:.2f}" for k in r["before"] if abs(r["before"][k] - r["stored"][k]) >= AGAIN]
    bad += [] if r["weights_unchanged"] else ["the weights changed"]
    bad += [] if r["layers"] == LAYERS else [f"{r['layers']} layers, not {LAYERS}"]
    if "spoiled" in r:
        bad += [] if mean(r["before"]) - mean(r["spoiled"]) > FALL else ["starting averages do not lower the score: the check cannot see what it looks for"]
        bad += [] if abs(mean(r["after"]) - mean(r["before"])) <= STILL else ["the renewal does not bring the score back"]
    return bad


def words(d: dict) -> list:
    """d: run -> after minus before, mean mIoU over the three levels."""
    (t, q), up = ([d[n] for n in s] for s in (TM, TMP)), lambda x: f"{x:+.2f}"
    if min(t) > RISE:
        rises, there = f"its pretrained runs move too, by {np.mean(q):+.1f} points on average, and ", "There its pretraining gains"
        less = "less than the stored scores say" if np.mean(t) > np.mean(q) else "no less than the stored scores say"
        there = f"{there} {less}" if max(map(abs, q)) <= STILL else f"There {rises}its pretraining gains {less}"
        w = [f"TerraMind-B's random start was scored too low, by about {np.mean(t):.1f} points on the selection crops. {there}; the test read was not repeated"]
    elif max(map(abs, t)) <= STILL:
        w = ["The averages are not what holds TerraMind-B's random start down at the last epoch"]
    else:
        w = ["No word by the rule"]
    w[0] += f" (seeds 42 and 43: {up(t[0])} and {up(t[1])})"
    far = [n for n in CONTROL if abs(d[n]) > STILL]
    return w + ["The control: " + (f"the scores of {', '.join(f'{n} ({up(d[n])})' for n in far)} depend on the averages by more than {STILL:g} point; this stands beside the main comparison" if far
                                   else f"none of the four pretrained runs moves by more than {STILL:g} point ({', '.join(up(d[n]) for n in CONTROL)})")]


def cmd_read(a) -> int:
    get = lambda n: json.loads((OUT / f"{n}.json").read_text())
    rs = {n: get(n) for n in TM + BESIDE + CONTROL}
    spoiled = get(f"{SPOILED}__spoiled")
    bad = {n: v for n, r in {**rs, "the spoiled one": spoiled}.items() for v in [valid(r) + ([] if r["code_sha256"] == CODE else ["another version"])] if v}
    if bad:
        raise SystemExit(f"the read is invalid: {bad}")
    d = {n: mean(r["after"]) - mean(r["before"]) for n, r in rs.items()}
    md = ["# Do the heads' running averages hold a score down? MM-5B, 1,788 selection crops, best-scoring saves", ""] + [f"- {w}" for w in words(d)]
    md += [f"- *The check can fail:* starting averages take {SPOILED} from {mean(spoiled['before']):.1f} to {mean(spoiled['spoiled']):.1f}, the renewal back to {mean(spoiled['after']):.1f}", "",
           "| Network | save of epoch | layers | mean mIoU before | after | with each batch's own statistics | L3 before | after |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {n} | {r['epoch']} | {r['layers']} | {mean(r['before']):.2f} | {mean(r['after']):.2f} | {mean(r['by_batch']):.2f} | {r['before']['L3']:.2f} | {r['after']['L3']:.2f} |" for n, r in rs.items()]
    (OUT / "read.md").write_text("\n".join(md) + "\n")
    (OUT / "read.json").write_text(json.dumps({"code_sha256": CODE, "words": words(d), "moved": d, "networks": rs, "spoiled": spoiled}, indent=1))
    print("\n".join(md))
    return 0


# ------------------------------------------------------------------------------------------------------------ the test
def cmd_test(a) -> int:
    import torch
    flat = dict.fromkeys(BESIDE + CONTROL, 0.2)
    said = lambda x, y, **k: words(flat | {TM[0]: x, TM[1]: y} | k)
    moved = lambda x: {TMP[0]: x, TMP[1]: x}
    r = {"both rise": said(5, 3)[0].startswith("TerraMind-B's random start was scored too low, by about 4.0 points on the selection crops. There its pretraining gains less than"),
         "both rise, and its pretrained runs by less": "There its pretrained runs move too, by +2.0 points on average, and its pretraining gains less than" in said(5, 3, **moved(2.0))[0],
         "both rise, and its pretrained runs by more": "by +6.0 points on average, and its pretraining gains no less than" in said(5, 3, **moved(6.0))[0],
         "one pretrained run outside is enough": "its pretrained runs move too" in said(5, 3, **{TMP[1]: 1.5})[0],
         "our pretrained runs do not change that sentence": said(5, 3, **{CONTROL[2]: 4.0})[0] == said(5, 3)[0],
         "no text speaks of the test read's worth": all("the test read was not repeated" in said(5, 3, **k)[0] for k in ({}, moved(2.0), moved(6.0))),
         "neither moves": said(.9, -1)[0].startswith("The averages are not what holds"),
         "anything else has no word": all(said(*x)[0].startswith("No word") for x in ((5, 2.6), (2.63, 5), (1.1, 0), (-5, -5), (0, 5))),
         "the control is quiet": said(5, 3)[1].startswith("The control: none"),
         "the control speaks": CONTROL[2] in said(5, 3, **{CONTROL[2]: -1.1})[1] and CONTROL[1] not in said(5, 3, **{CONTROL[2]: -1.1})[1]}
    ok = {"before": {"L1": 60.0, "L2": 40.0, "L3": 20.0}, "stored": {"L1": 60.05, "L2": 40.0, "L3": 20.0}, "after": {"L1": 60.5, "L2": 40.0, "L3": 20.0}, "weights_unchanged": True, "layers": LAYERS}
    low = {"L1": 30.0, "L2": 20.0, "L3": 10.0}
    r["a sound network passes"] = not valid(ok) and not valid(ok | {"spoiled": low})
    r["each fault is seen"] = all(valid(ok | x) for x in ({"stored": ok["stored"] | {"L3": 20.2}}, {"weights_unchanged": False}, {"layers": 36}, {"spoiled": ok["before"]}, {"spoiled": low, "after": low}))
    near_ = lambda p, q: bool(torch.allclose(p, q, atol=1e-5))
    torch.manual_seed(0)                                                              # a small network: a convolution, the averages, dropout
    m = torch.nn.Sequential(torch.nn.Conv2d(2, 3, 1), torch.nn.BatchNorm2d(3), torch.nn.Dropout(0.5))
    xs, ys = ([torch.randn(4, 2, 5, 5) * s + s for _ in range(6)] for s in (1.0, 3.0))
    m.train()
    for x in ys:
        m(x)
    old, h = m[1].running_mean.clone(), weights_hash(m)
    m.eval()
    x = xs[0]
    by_batch, m2 = in_batches(m, lambda: m(x)), m[0](x)
    r["by batch: that batch's own mean and spread"] = near_(by_batch, (m2 - m2.mean((0, 2, 3), keepdim=True)) / (m2.var((0, 2, 3), unbiased=False, keepdim=True) + 1e-5).sqrt() * m[1].weight.view(1, -1, 1, 1) + m[1].bias.view(1, -1, 1, 1))
    r["by batch: the running averages stay, the layer goes back"] = near_(m[1].running_mean, old) and m[1].momentum == 0.1 and not m[1].training and not near_(m(x), by_batch)
    n = renew(m, iter(xs), lambda m, x: m(x))
    f = [m[0](x).detach() for x in xs]
    want = torch.stack([q.mean((0, 2, 3)) for q in f]).mean(0), torch.stack([q.var((0, 2, 3)) for q in f]).mean(0)
    r["the averages are the plain mean over the batches"] = n == 6 and near_(m[1].running_mean, want[0]) and near_(m[1].running_var, want[1])
    r["control: the old averages are not"] = not near_(old, want[0])
    r["nothing else changed"] = weights_hash(m) == h and m[1].momentum == 0.1 and not any(x.training for x in m.modules())
    with torch.no_grad():
        m[0].weight += 1
    r["control: a changed weight changes the hash"] = weights_hash(m) != h
    print(json.dumps(r, indent=1), "\ntest", "PASS" if all(r.values()) else "FAIL")
    return 0 if all(r.values()) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("one", "read", "test"))
    ap.add_argument("--run", choices=TM + BESIDE + CONTROL)
    ap.add_argument("--expect-gpu")
    ap.add_argument("--spoil", action="store_true")
    a = ap.parse_args()
    if a.cmd == "one" and not (a.run and a.expect_gpu):
        ap.error("one needs --run and --expect-gpu")
    return {"one": cmd_one, "read": cmd_read, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
