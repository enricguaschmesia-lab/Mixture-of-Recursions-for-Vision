#!/usr/bin/env python
"""Paper C: can three heads be trained to agree? TerraMind-B from pixels on MM-5B, one decoder per level, exactly the stored arm
(terramind_ft.py: first weights, crops, recipe, both saves, maps, counts) with one thing changed, the training loss. `mor` env.

  plain     the stored arm: the mean of the three levels' cross-entropies
  hierars   + HieraRS's path term (arXiv 2507.08741v3, Eqs. 16-24; no code is released): the cross-entropy of the true path among the
            tree's valid paths, a path's score being the sum of its levels' log-probabilities. The paper does not state its weight
            alpha; 1 here, its default for the levels. Divided by 1 + alpha, so that it equals `plain` where the heads give nothing to
            impossible combinations
  penalty1, penalty10   + minus the log of the probability that the three heads, taken as independent, give to valid paths, times 1 or 10
            (as large as one level's cross-entropy, or ten times that). The weight is chosen on the selection crops, at seed 42

On paper the path term is the sum of the three cross-entropies plus the log of the probability on valid paths. So where the heads contradict
each other HieraRS's term adds nothing, whatever its weight, and the penalty does.

    gate                                                     CPU  K1-K8
    card    --expect-gpu CARD                                a step's memory and time at the full batch, for each loss
    train   --arm hierars|penalty1|penalty10 --seed S --expect-gpu CARD      seed 43 of a penalty: the chosen weight only
    predict --arm A --split val --expect-gpu CARD            the selection crops, best-scoring save, seed 42
    choose                                                   CPU  the penalty's weight
    predict --arm A --seed S --save score|loss --split test --arms hierars [penalty] --expect-gpu CARD   once every run of --arms is finished
    count   --arms hierars [penalty]                         CPU
    read    --arms hierars [penalty]                         CPU  the statements fixed beforehand
THE MEASURE  of the labelled pixels where L3 is wrong, the share whose three levels contradict the tree. A control chose it: between four
TerraMind-B arms of one design and very different accuracy it found no difference in 12 comparisons, and moved by up to 2.1 points. The
share among the pixels with any level wrong found 2, and the share on the pixels both networks get wrong found 10, always in favour of the
weaker arm. Those two are printed beside it
K1  the path term and the probability on valid paths equal a count over all 4 x 9 x 18 combinations (control: normalised over all of them)
K2  heads that contradict each other cost the path term nothing and the penalty a lot; heads that agree on a wrong path the reverse
K3  through the frozen loop: with weight 0 it ends at the frozen loop's own weights (controls: with either loss's weight it does not)
K4  the logits of unlabelled pixels do not enter (control: those of labelled pixels do)
K5  the reader gives the stored arms' shares, 18.8, 12.5 and 1.4 % (control: the maps of the best path read 0)
K6  every statement comes out of planted numbers (control: another case's words)
K7  the counts on the pixels two maps both get wrong, on planted maps (control: the two maps exchanged)
K8  the rule for the penalty's weight on planted scores, each of its branches, and what the sentence adds about a weight set aside (control: another margin)
"""
import argparse
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np                                                                    # noqa: E402
import terramind_ft as TF                                                             # noqa: E402
import terramind_ft_among_wrong as AW                                                 # noqa: E402
import terramind_ft_read as RD                                                        # noqa: E402

R, PX = RD.R, TF.PX
CODE = hashlib.sha256(Path(__file__).read_bytes() + AW.CODE.encode()).hexdigest()           # AW's holds terramind_ft's and terramind_ft_read's
OUT = TF.OUT / "treeloss"
ARMS, SEEDS, SAVES, BAR = ("hierars", "penalty1", "penalty10"), (42, 43), ("score", "loss"), 3.0
WEIGHT = {"plain": 0.0, "hierars": 1.0, "penalty1": 1.0, "penalty10": 10.0}
NEAR, SHIFT, MARGIN = 2.0, 2.1, 2.6343055154989017          # points: "as rarely as"; what accuracy alone moved the measure by; the token arm's margin between two runs
NAME, STORED = "mm5b_pixels_{arm}_all_upernet_lr0.0001_fixed_s{seed}", "mm5b_pixels_all_upernet_lr0.0001_fixed_s{seed}"
WHAT = {"hierars": "HieraRS's loss"} | {f"penalty{w}": f"a penalty on combinations the tree does not have, weight {w}" for w in (1, 10)}
SAVE, masks, shared, side = AW.SAVE, AW.masks, AW.shared, AW.side
FAIL = "the read is invalid: "
done = lambda run: json.loads((TF.RUNS / run / "done.json").read_text())
_run_name = TF.run_name
TF.run_name = lambda a: (NAME.format(arm=a.tree_loss, seed=a.seed) + ("_smoke" if a.smoke else "")) if getattr(a, "tree_loss", None) else _run_name(a)


# ------------------------------------------------------------------------------------------------------------ the losses
def terms(q1, q2, q3, t3):
    """Per labelled pixel, over the real classes: HieraRS's path term, and minus the log of the probability on valid paths."""
    import torch
    L = t3 > 0
    lp = [q.float().movedim(1, -1)[L][:, 1:].log_softmax(-1) for q in (q1, q2, q3)]
    p1, p2 = (torch.as_tensor(p[1:].astype(np.int64) - 1, device=q3.device) for p in (R.P1, R.P2))
    s = lp[0][:, p1] + lp[1][:, p2] + lp[2]                                   # a valid path is named by its L3 class
    z = s.logsumexp(-1)
    return z - s.gather(-1, (t3[L] - 1)[:, None])[:, 0], -z


class TreeLoss:
    """Stands in for F.cross_entropy inside terramind_ft's loop, which calls it for L1, L2 and L3 in turn and divides their sum by 3. The
    third call returns the extra term too. The selection loss (summed, no gradient) stays the plain one, so both saves keep their meaning."""

    def __init__(self, arm: str, weight: float | None = None):
        self.arm, self.w, self.seen, self.steps = arm, WEIGHT[arm] if weight is None else weight, [], 0

    def __enter__(self):
        import torch.nn.functional as F
        self.real, F.cross_entropy = F.cross_entropy, self
        return self

    def __exit__(self, *_):
        import torch.nn.functional as F
        F.cross_entropy = self.real

    def __call__(self, q, t, **kw):
        import torch
        ce = self.real(q, t, **kw)
        if kw.get("reduction", "mean") != "mean" or not torch.is_grad_enabled():
            return ce
        self.seen.append((q, t, ce))
        k = len(self.seen)
        if q.shape[1] != R.NCLS[k] + 1:
            raise SystemExit("the levels do not come in the order L1, L2, L3")
        if k < 3:
            return ce
        (q1, _, c1), (q2, _, c2), (q3, t3, c3) = self.seen
        self.seen, self.steps = [], self.steps + 1
        path, off = (x.mean() for x in terms(q1, q2, q3, t3))
        return c3 + (self.w * off if self.arm.startswith("penalty") else self.w / (1 + self.w) * (path - (c1 + c2 + c3)))


def settings(arm, seed, smoke=None, gpu="TITAN V", weight=None):
    return argparse.Namespace(cmd="train", way="all", decoder="upernet", lr=1e-4, schedule="fixed", seed=seed, input="pixels", levels=[1, 2, 3], smoke=smoke, repeat=False,
                              die_after=0, expect_gpu=gpu, tree_loss=arm, tree_weight=WEIGHT[arm] if weight is None else weight, added_by=CODE)


def gated() -> None:
    g = json.loads((OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the gate has not passed on this version")


def cmd_card(a) -> int:
    """Eight steps at the full batch with each loss, as the loop takes them."""
    import torch
    import torch.nn.functional as F
    gated()
    gpu, out, D, tr = PX.card(a.expect_gpu), {}, TF.Data("pixels"), PX.e6_dataset("train", 42)
    par = {k: torch.from_numpy(v.astype(np.int64)).cuda() for k, v in TF.parents().items()}
    views = np.asarray([tr.view_at(i, 0) for i in range(8 * TF.BATCH)], np.int64)
    for arm in ("plain", *ARMS):
        torch.cuda.empty_cache(), torch.cuda.reset_peak_memory_stats()
        m = TF.build("pixels", "upernet", [1, 2, 3], 42).cuda().train()
        opt, sc, took, loss = torch.optim.AdamW(m.parameters(), lr=1e-6, weight_decay=TF.WD), torch.amp.GradScaler("cuda"), [], []
        with TreeLoss(arm) if arm != "plain" else contextlib.nullcontext() as T:
            for x, y in D.batches(views):
                torch.cuda.synchronize()
                t0, (x, y) = time.time(), (x.cuda(), y.cuda().long())
                with torch.autocast("cuda", dtype=torch.float16):
                    o = TF.heads(m, TF.forward(m, x, "pixels"))
                l = sum(F.cross_entropy(q.float(), par[int(k[1])][y], ignore_index=0) for k, q in o.items()) / len(o)
                opt.zero_grad(set_to_none=True)
                sc.scale(l).backward(), sc.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(), TF.CLIP)
                sc.step(opt), sc.update()
                torch.cuda.synchronize()
                took.append(time.time() - t0), loss.append(float(l.detach()))
        out[arm] = {"GB": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2), "ms_per_step": round(1000 * float(np.median(took[2:]))), "loss": loss, "extra_terms": T.steps if T else 0}
        del m, opt, sc, o, l
    ok = all(v["GB"] < 11.3 and np.isfinite(v["loss"]).all() and v["extra_terms"] == 8 * (n != "plain") for n, v in out.items())
    TF.put(OUT / "card.json", {"when": TF.now(), "ok": ok, "gpu": gpu, "code_sha256": CODE, **out})
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


def cmd_train(a) -> int:
    gated()
    c = json.loads((OUT / "card.json").read_text())
    if not (c["ok"] and c["code_sha256"] == CODE):
        raise SystemExit("the card's check has not passed on this version")
    if a.arm != "hierars" and a.seed != 42 and a.arm != chosen():
        raise SystemExit("only the chosen weight gets its second seed")
    with TreeLoss(a.arm) as T:
        rc = TF.cmd_train(settings(a.arm, a.seed, gpu=a.expect_gpu))
    print(f"{T.steps} steps with {WHAT[a.arm]}", flush=True)
    return rc


def pick(t: dict, margin: float = MARGIN) -> str:
    """t: arm -> {"share", "L3"} on the selection crops, with "plain". The lower share of contradictions among the weights that keep L3 within the
    margin of the plain run's; if none does, the higher L3; a tie goes to weight 1."""
    two = ("penalty1", "penalty10")
    fit = [k for k in two if t[k]["L3"] >= t["plain"]["L3"] - margin]
    return min(fit, key=lambda k: t[k]["share"]) if fit else max(two, key=lambda k: t[k]["L3"])


def choice_says(t: dict, arm: str) -> str:
    """What the main sentence adds about the choice: a cost in accuracy when neither weight keeps L3, and a weight set aside although it contradicts less."""
    other, w = "penalty10" if arm == "penalty1" else "penalty1", lambda k: f"{WEIGHT[k]:g}"
    lost, says = lambda k: t["plain"]["L3"] - t[k]["L3"], ""
    if min(lost("penalty1"), lost("penalty10")) > MARGIN:
        says += f". On the selection crops, at one seed, the penalty costs accuracy: {lost('penalty1'):.1f} points at L3 with weight 1 and {lost('penalty10'):.1f} with weight 10"
    if t[other]["share"] < t[arm]["share"]:
        says += f". Weight {w(other)} contradicted less on the selection crops ({t[other]['share']:.1f} against {t[arm]['share']:.1f}%), but lost {lost(other):.1f} points at L3 there and was not taken"
    return says


def cmd_choose(a) -> int:
    gated()
    D, t = TF.Data("pixels"), {}
    views = np.sort(D.v.view[D.v.split == "val"].to_numpy())
    y = np.stack([D.label(v) for v in views])
    for arm in ("plain", "penalty1", "penalty10"):
        d, f = done(run_of(arm, 42)), TF.RUNS / run_of(arm, 42) / "maps_val_score"
        m = json.loads((f / "metadata.json").read_text())
        x = [np.load(f / f"argmax_L{k}.npy") for k in (1, 2, 3)]
        _, no, w3 = masks(x, y)
        L = y > 0
        l3 = TF.score(np.bincount((y[L].astype(int) - 1) * 18 + x[2][L] - 1, minlength=18 * 18).reshape(18, 18))
        if m["weights_sha256"] != d["top_sha256"] or m["views_sha256"] != hashlib.sha256(views.astype(np.int64).tobytes()).hexdigest() or abs(l3 - d["miou"][str(d["top"])]["L3"]) > 1e-6:
            raise SystemExit(f"{arm}: the selection maps are not this run's, or not in the labels' order ({l3})")
        t[arm] = {"share": 100 * float((w3 & no).sum() / w3.sum()), "L3": l3, "run": run_of(arm, 42)}
    got = pick(t)
    TF.put(OUT / "choice.json", {"when": TF.now(), "code_sha256": CODE, "arm": got, "kept_L3_within_the_margin": [k for k in t if t[k]["L3"] >= t["plain"]["L3"] - MARGIN], "selection": t})
    print(json.dumps({"choice": got, **t}, indent=1))
    return 0


def chosen() -> str:
    c = json.loads((OUT / "choice.json").read_text())
    if c["code_sha256"] != CODE:
        raise SystemExit("the penalty's weight was chosen by another version")
    return c["arm"]


resolved = lambda arms: [chosen() if a == "penalty" else a for a in arms]


def finished(arms) -> None:
    """Every run of these arms: 25 epochs, its own checks passed, and the stored arm's first weights, crops and card."""
    for arm in arms:
        for s in SEEDS:
            f = TF.RUNS / NAME.format(arm=arm, seed=s) / "done.json"
            if not f.exists():
                raise SystemExit(FAIL + f"{arm}, seed {s}, is not finished")
            d, ref = json.loads(f.read_text()), done(STORED.format(seed=s))
            if d["diverged"] or d["epoch"] != 25 or not (d["wrong_image_ok"] and d["top_ok"] and d["reread_ok"]) or any(d[k] != ref[k] for k in ("init_sha256", "views", "gpu")) \
                    or d["cfg"]["tree_loss"] != arm or d["cfg"]["tree_weight"] != WEIGHT[arm]:
                raise SystemExit(FAIL + f"{arm}, seed {s}: not a finished, checked run from the stored arm's start, crops and card")


def cmd_predict(a) -> int:
    gated()
    if a.split == "test":
        finished(resolved(a.arms))
        if a.arm not in resolved(a.arms):
            raise SystemExit("test maps are written for the arms that are read only")
    elif (a.seed, a.save) != (42, "score"):
        raise SystemExit("the weight is chosen at seed 42, on the best-scoring save")
    return RD.cmd_predict(argparse.Namespace(run=NAME.format(arm=a.arm, seed=a.seed), split=a.split, save=a.save, draws=False, limit=0, expect_gpu=a.expect_gpu))


run_of = lambda arm, seed: STORED.format(seed=seed) if arm == "plain" else NAME.format(arm=arm, seed=seed)


def cmd_count(a) -> int:
    a.arms = resolved(a.arms)
    for arm in a.arms:
        for s in SEEDS:
            for save in SAVES:
                RD.cmd_count(argparse.Namespace(who=f"{NAME.format(arm=arm, seed=s)}@{save}", ways=None))
    v = R.test_views()
    scene, names = R.scene_index(v, np.arange(len(v)))
    truth, z = np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r"), {}

    def add(k, s, x):
        z.setdefault(k, np.zeros((len(names), len(x))))[s] += x
    for seed in SEEDS:
        w = RD.ways(f"ours_{seed}")
        O = {"vote": w["sequence"], **{f"sample{j}": w[f"one_chain_{j}"] for j in range(8)}}
        X = {(n, sv): RD.ways(f"{run_of(n, seed)}@{sv}")["alone"] for n in ("plain", *a.arms) for sv in SAVES}
        for i in range(len(v)):
            s, t = scene[i], np.asarray(truth[i])
            o, x = ({k: masks(f(i), t) for k, f in q.items()} for q in (O, X))
            for k, m in o.items():
                add(f"ours|{k}|L3|{seed}", s, (m[2].sum(), (m[2] & m[1]).sum()))
            for (n, sv), m in x.items():
                add(f"{n}|{sv}|L3|{seed}", s, (m[2].sum(), (m[2] & m[1]).sum()))
                for k, y in {**({} if n == "plain" else {"plain": x["plain", sv]}), **o}.items():
                    add(f"{n}|{sv}|{k}|{seed}", s, shared(m, y))
    np.savez(OUT / "pairs.npz", code=CODE, arms=np.array(a.arms), **z)
    return 0


# ---------------------------------------------------------------------------------------------------------- the reading
def broken(z: dict, W: np.ndarray) -> tuple:
    bad, wrong = z["lab"] - z["v"], z["lab"] - z["right"]
    return 100 * bad.sum() / wrong.sum(), 100 * (W @ bad) / (W @ wrong)


def one(who: str, way: str, W: np.ndarray) -> dict:
    z = RD.load(who, way)
    return RD.stats(z, W) | {"broken": broken(z, W)}


def averaged(xs: list) -> dict:
    """The mean over one seed's samples, point and replicates."""
    return {k: (float(np.mean([x[k][0] for x in xs])), np.mean([x[k][1] for x in xs], 0)) for k in xs[0]}


def ours(W: np.ndarray) -> dict:
    return {"vote": RD.mean([one(f"ours_{s}", "sequence", W) for s in SEEDS]),
            "sample": RD.mean([averaged([one(f"ours_{s}", f"one_chain_{j}", W) for j in range(8)]) for s in SEEDS])}


def share(z, nu: int, W: np.ndarray) -> tuple:
    return 100 * z[:, nu].sum() / z[:, 0].sum(), 100 * (W @ z[:, nu]) / (W @ z[:, 0])


def pairs(z: dict, arm: str, save: str, other: str, W: np.ndarray, L3: bool = False) -> dict:
    """arm minus other, on the pixels both get wrong; or, with L3, each on the pixels where its own L3 is wrong. "sample": the mean over our 8."""
    ks = [f"sample{j}" for j in range(8)] if other == "sample" else [other]
    own = lambda s: averaged([{"x": share(z[f"{arm}|{save}|L3|{s}"] if L3 else z[f"{arm}|{save}|{k}|{s}"], 1, W)} for k in ks])
    its = lambda s: averaged([{"x": share(z[f"plain|{save}|L3|{s}" if other == "plain" else f"ours|{k}|L3|{s}"], 1, W) if L3 else share(z[f"{arm}|{save}|{k}|{s}"], 2, W)} for k in ks])
    return RD.compare(RD.mean([own(s) for s in SEEDS]), RD.mean([its(s) for s in SEEDS]), "x")


def against_plain(c: dict) -> str:
    w = {0: "no difference found", -1: "less often", 1: "more often"}[side(c)]
    return w if c["over_gaps"] or not side(c) else w + ", but within a seed gap: not a finding"


def against_ours(c: dict) -> str:
    """TerraMind-B's arm against our maps. It is the more accurate one, and accuracy alone can move the measure by SHIFT towards the weaker: so
    "more often" has to exceed that too."""
    if side(c) < 0 and c["over_gaps"]:
        return "less often than"
    if c["ci"][1] <= NEAR:
        return "almost as rarely as" if side(c) > 0 else "as rarely as"
    return "more often than" if side(c) > 0 and c["over_gaps"] and c["difference"] > SHIFT else "not settled against"


def accuracy(c: dict) -> str:
    if side(c) == 0:
        tight = c["ci"][0] > -BAR and c["ci"][1] < BAR and all(max(s) - min(s) < BAR for s in c["seeds"])
        return "within 3 points" if tight else "no difference found, and one of 3 points or more is not ruled out"
    short = " and ".join(w for w, x in (("under 3 points", abs(c["difference"]) < BAR), ("within a seed gap", not c["over_gaps"])) if x)
    return ("higher" if c["difference"] > 0 else "lower") + (f", but {short}: not a finding" if short else "")


FEW = ("less often than", "as rarely as", "almost as rarely as")


FREE = ". The best path of the tree removes every contradiction of any model at no cost in training"


def verdict(arm: str, plain: str, vote: str, sample: str, C: dict, sel: dict | None = None) -> str:
    """C: the comparisons where L3 is wrong, for their shares, interval and seed gap. sel: the selection scores the penalty's weight was chosen on."""
    c, last = C["plain_L3"], "which picks a valid path, makes the maps fit the tree"
    if arm == "hierars":
        if plain == "less often":
            return "HieraRS's loss makes TerraMind-B's three heads contradict each other less often" + FREE
        if plain == "more often":
            return f"With HieraRS's loss TerraMind-B's three heads contradict each other more often. In its method only the last step, {last}"
        return f"We did not find that HieraRS's loss makes TerraMind-B's three heads contradict each other less often ({c['terramind']:.1f} against {c['ours']:.1f}%, {c['difference']:+.1f} [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}]); " \
               f"an effect below {c['largest_seed_gap']:.1f} points, the distance between two seeds, could not have been found. In its method the last step, {last}"
    most = "; 10 is the strongest we tried" if WEIGHT[arm] == 10 else ""
    begin = f"With a penalty on impossible combinations (weight {WEIGHT[arm]:g}, chosen from 1 and 10{most})"
    head = begin + ", TerraMind-B's three heads contradict the tree "
    near = lambda w, x: f"{w} {x}" + (f" (within {NEAR:.0f} points)" if "as rarely as" in w else "")
    tail = f". Without being given the tree, our vote of 8 reads {C['vote_L3']['ours']:.1f}% and one of our samples {C['sample_L3']['ours']:.1f}%; TerraMind-B's heads without the penalty read {c['ours']:.1f}%" + FREE + choice_says(sel, arm)
    one = "one of our coarse-to-fine samples"
    if vote in FEW:
        return head + near(vote, "our coarse-to-fine vote of 8") + tail
    if vote == "more often than":
        if sample == "not settled against":
            return head + f"more often than our coarse-to-fine vote of 8; against {one} it is not settled" + tail
        return head + near(sample, one) + f", {'but' if sample in FEW else 'and'} more often than our vote of 8" + tail
    if sample == "not settled against":
        return begin + " it is not settled whether TerraMind-B's three heads contradict the tree as rarely as our coarse-to-fine maps" + tail
    return head + near(sample, one) + "; against our vote of 8 it is not settled" + tail


LABEL = {"sentence": "In one sentence", "plain": "Contradictions, against the plain loss", "vote": "Contradictions, against our coarse-to-fine vote of 8", "sample": "Contradictions, against one of our coarse-to-fine samples",
         "miou1": "L1 mIoU, against the plain loss", "miou2": "L2 mIoU, against the plain loss", "miou3": "L3 mIoU, against the plain loss", "lead": "L3 mIoU, against our coarse-to-fine vote of 8"}


def words(arm: str, C: dict, sel: dict | None = None) -> dict:
    """C: "plain_L3", "vote_L3", "sample_L3" on the share where L3 is wrong (and beside it "plain", "plain_both", ...); "miou1".."miou3" against the
    plain loss; "lead" on L3 mIoU against our vote."""
    p, v, s = (f(C[f"{k}_L3"]) for f, k in ((against_plain, "plain"), (against_ours, "vote"), (against_ours, "sample")))
    return {"sentence": verdict(arm, p, v, s, C, sel), "plain": p, "vote": v, "sample": s, **{k: accuracy(C[k]) for k in ("miou1", "miou2", "miou3", "lead")}}


def size(c: dict) -> str:
    return f"{c['terramind']:.1f} against {c['ours']:.1f}, {c['difference']:+.1f} [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}], seed gap {c['largest_seed_gap']:.1f}"


def statements(arm: str, C: dict, sel: dict | None = None) -> dict:
    """C: {save: comparisons}. Both saves in one sentence where their words differ, and every statement with its sizes at both."""
    w, out = {s: words(arm, C[s], sel) for s in SAVES}, {}
    said = lambda s, k: w[s][k] if k != "sentence" else w[s]["plain"] if arm == "hierars" else (w[s]["vote"], w[s]["sample"])          # the words, not the numbers in them
    for k, x in w["score"].items():
        out[k] = x if said("loss", k) == said("score", k) else f"{x} | at the lowest-loss save: {w['loss'][k]}"
        parts = (("plain_L3", "with it and without it, "), ("vote_L3", "with it and in our vote of 8, "), ("sample_L3", "with it and in one of our samples, "), ("miou3", "L3 mIoU, with it and without it, "), ("lead", "L3 mIoU, with it and in our vote of 8, ")) if k == "sentence" else \
            ((f"{k}_L3", "where L3 is wrong, "), (k, "beside it, among all wrong pixels, "), (f"{k}_both", "on the pixels both get wrong, ")) if k in ("plain", "vote", "sample") else ((k, ""),)
        out[k] += " (" + " || ".join(f"{SAVE[s]} save: " + "; ".join(f"{n}{size(C[s][q])}" for q, n in parts) for s in SAVES) + ")"
    return out


def compared(x: dict, plain: dict, our: dict, z: dict, arm: str, save: str, W: np.ndarray) -> dict:
    return {**{f"{k}{e}": pairs(z, arm, save, k, W, bool(e == "_L3")) for k in ("plain", "vote", "sample") for e in ("_both", "_L3")}, "plain": RD.compare(x, plain, "broken"), "vote": RD.compare(x, our["vote"], "broken"), "sample": RD.compare(x, our["sample"], "broken"),
            **{f"miou{k}": RD.compare(x, plain, f"miou{k}") for k in (1, 2, 3)}, "lead": RD.compare(x, our["vote"], "miou3")}


def cmd_read(a) -> int:
    gated()
    a.arms = resolved(a.arms)
    finished(a.arms)
    W = R.boot_weights(RD.SCENES)
    our, out, md = ours(W), {}, [f"# TerraMind-B's three heads trained to agree, MM-5B's test crops ({TF.now()}; seeds 42 and 43)", ""]
    T, C, z = {}, {}, dict(np.load(OUT / "pairs.npz"))
    if str(z["code"]) != CODE or not set(a.arms) <= set(z["arms"].tolist()):
        raise SystemExit(FAIL + "the pairs were counted by another version or for other arms")
    old = [float(np.mean([share(z[f"{k}|{s}"], n, W)[0] for s in SEEDS])) for k, n in (("plain|score|vote", 1), ("plain|score|vote", 2), ("plain|score|sample0", 1), ("plain|score|sample0", 2), ("ours|vote|L3", 1), ("ours|sample0|L3", 1))]
    if max(abs(x - y) for x, y in zip(old, (17.71, 1.21, 18.55, 10.53, 0.99, 9.38))) > 0.02:        # the stored arms, counted twice on 26 December
        raise SystemExit(FAIL + f"the stored arms' shares do not come out again: {old}")
    at_L3 = lambda keys: RD.mean([averaged([{"x": share(z[f"{k}|L3|{s}"], 1, W)} for k in keys]) for s in SEEDS])["x"]
    for k, keys in (("vote", ["ours|vote"]), ("sample", [f"ours|sample{j}" for j in range(8)])):
        our[k]["at_L3"] = at_L3(keys)
    for s in SAVES:
        T[s] = {}
        for arm in ("plain", *a.arms):
            who = [f"{run_of(arm, k)}@{s}" for k in SEEDS]
            T[s][arm], T[s][f"{arm}, best path"] = (RD.mean([one(w, way, W) for w in who]) for way in ("alone", "path"))
            T[s][arm]["at_L3"], T[s][f"{arm}, best path"]["at_L3"] = at_L3([f"{arm}|{s}"]), {"point": 0.0, "reps": np.zeros(len(W)), "seeds": [0.0, 0.0]}      # the best path is valid by construction
            for w, x in zip(who, T[s][arm]["miou3"]["seeds"]):
                if not one(w, "wrong", W)["miou3"][0] < 0.5 * x:
                    raise SystemExit(FAIL + f"{w} does not depend on its image")
        C[s] = {arm: compared(T[s][arm], T[s]["plain"], our, z, arm, s, W) for arm in a.arms}
    pen = json.loads((OUT / "choice.json").read_text()) if a.arms != ["hierars"] else None
    for arm in a.arms:
        out[arm] = statements(arm, {s: C[s][arm] for s in SAVES}, pen and pen["selection"])
        md += [f"## {WHAT[arm][0].upper() + WHAT[arm][1:]}", ""] + [f"- **{LABEL[k]}:** {x}" for k, x in out[arm].items()] + [""]
    if pen:
        md += [f"## The penalty's weight, chosen on the selection crops (seed 42, best-scoring save): {WEIGHT[pen['arm']]:g}", "", "| loss | contradicting where L3 is wrong, % | L3 mIoU | L3 within 2.63 points of the plain loss |", "|---|---|---|---|"]
        md += [f"| {n} | {pen['selection'][k]['share']:.1f} | {pen['selection'][k]['L3']:.1f} | {'yes' if k in pen['kept_L3_within_the_margin'] else 'no'} |" for k, n in (("plain", "plain"), ("penalty1", "penalty, weight 1"), ("penalty10", "penalty, weight 10"))] + [""]
    f = lambda q, n=1: f"{q['point']:.{n}f} [{R.interval(q['reps'])[0]:.{n}f}, {R.interval(q['reps'])[1]:.{n}f}] ({' / '.join(f'{z:.{n}f}' for z in q['seeds'])})"
    keys = (("miou1", "L1"), ("miou2", "L2"), ("miou3", "L3"), ("at_L3", "contradicting where L3 is wrong, %"), ("broken", "contradicting among all wrong, %"), ("agree_share", "fits the tree, %"), ("agree", "agreement (0 chance, 1 always)"), ("right", "all three right, %"), ("wrong_agree", "agree on a wrong answer, %"))
    for s in SAVES:
        md += [f"## {SAVE[s].capitalize()} save", "", "| maps | " + " | ".join(n for _, n in keys) + " |", "|---" * (len(keys) + 1) + "|"]
        md += [f"| {n} | " + " | ".join(f(x[k], 3 if k == "agree" else 1) for k, _ in keys) + " |" for n, x in {**T[s], "ours, coarse to fine, vote of 8": our["vote"], "ours, coarse to fine, one sample": our["sample"]}.items()]
        md += [""]
    TF.put(OUT / "read.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "arms": a.arms, "choice": pen, "statements": out, "differences": C,
                               "table": {s: {n: {k: {"point": q["point"], "ci": list(R.interval(q["reps"])), "seeds": q["seeds"]} for k, q in x.items()} for n, x in T[s].items()} for s in SAVES}})
    (OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# ------------------------------------------------------------------------------------------------------------ the gate
def cmd_gate(a) -> int:
    import torch
    r, g = {}, torch.Generator().manual_seed(0)
    q = [2 * torch.randn(2, R.NCLS[k] + 1, 5, 6, generator=g, dtype=torch.float64) for k in (1, 2, 3)]
    t = torch.randint(0, 19, (2, 5, 6), generator=g)
    L, float_ = t > 0, torch.Tensor.float
    path, off = terms(*q, t)
    p = [x.float().movedim(1, -1)[L][:, 1:].softmax(-1).double() for x in q]
    allp = torch.einsum("ni,nj,nk->nijk", *p)                                 # every combination of the three levels
    valid = torch.zeros(4, 9, 18, dtype=torch.bool)
    for c in range(1, 19):
        valid[R.P1[c] - 1, R.P2[c] - 1, c - 1] = True
    c3 = t[L] - 1
    P1, P2 = (torch.as_tensor(x[1:].astype(np.int64) - 1) for x in (R.P1, R.P2))
    true, on = allp[torch.arange(len(c3)), P1[c3], P2[c3], c3], (allp * valid).sum((1, 2, 3))
    near = lambda x, y: float((x - y).abs().max())
    r["K1"] = {"ok": near(path, -(true / on).log()) < 1e-4 and near(off, -on.log()) < 1e-4 and int(valid.sum()) == 18, "ctrl": near(path, -true.log()) > 0.1,
               "labelled pixels": int(L.sum()), "error": near(path, -(true / on).log())}

    def pixel(l1, l2, l3):
        """One pixel of true class 1 whose heads are sure of these classes."""
        z = [torch.full((1, R.NCLS[k] + 1, 1, 1), -20.0) for k in (1, 2, 3)]
        for x, cls in zip(z, (l1, l2, l3)):
            for c, v in cls.items():
                x[0, c] = v
        return tuple(float(x) for x in terms(*z, torch.ones(1, 1, 1, dtype=torch.long)))
    far = int(np.flatnonzero(R.P1 == 2)[0])                                   # an L3 class under another L1
    clash = pixel({1: 0.0}, {1: 0.0}, {1: 0.0, far: 1.0})
    agree = pixel({1: 0.0, 2: 8.0}, {1: 0.0, int(R.P2[far]): 8.0}, {1: 0.0, far: 8.0})

    def pull(arm):
        """How hard the loss as trained pulls the true L3 class up, on a pixel whose L1 and L2 are sure and right and whose L3 is sure of a class that
        leaves the tree, with the true one second."""
        z = [torch.full((1, R.NCLS[k] + 1, 1, 1), -20.0) for k in (1, 2, 3)]
        z[0][0, 1], z[1][0, 1], z[2][0, far], z[2][0, 1] = 0.0, 0.0, 0.0, -8.0
        z[2].requires_grad_()
        t1, wt = [torch.ones(1, 1, 1, dtype=torch.long)] * 3, WEIGHT[arm]
        ce = sum(torch.nn.functional.cross_entropy(q, y, ignore_index=0) for q, y in zip(z, t1))
        a_, b_ = (q.mean() for q in terms(*z, t1[2]))
        (((ce + wt * b_) if arm.startswith("penalty") else ce + wt / (1 + wt) * (a_ - ce)) / 3).backward()
        return round(-float(z[2].grad[0, 1]), 3)
    pulls = {k: pull(k) for k in WEIGHT}
    r["K2"] = {"ok": clash[0] < 1e-3 and clash[1] > 1.0 and [round(pulls[k] / pulls["plain"], 1) for k in ("hierars", "penalty1", "penalty10")] == [0.5, 2.0, 11.0], "ctrl": agree[0] > 1.0 and agree[1] < 0.01, "contradicting [path term, penalty]": clash, "agreeing on a wrong path": agree, "pull on the true L3 class of a contradicting pixel": pulls}
    keep, ends = TF.RUNS, {}
    for n, arm, w in (("frozen loop", None, None), ("weight 0", "hierars", 0.0), ("hierars", "hierars", 1.0), ("penalty1", "penalty1", 1.0), ("penalty10", "penalty10", 10.0)):
        TF.RUNS = OUT / "gate_smoke" / CODE[:12] / n.replace(" ", "_")
        s = settings(arm or "plain", 42, "cpu", weight=w or 0.0)
        if arm is None:
            s.tree_loss = None
            TF.cmd_train(s)
        else:
            with TreeLoss(arm, w) as T:
                TF.cmd_train(s)
        d = json.loads((TF.RUNS / TF.run_name(s) / "done.json").read_text())
        ends[n] = {"weights": d["last_weights_sha256"], "selection": d["hist"], "train": d["train_loss"], "extra_terms": 0 if arm is None else T.steps, "init": d["init_sha256"]}
    TF.RUNS = keep
    x = {n: e["weights"] for n, e in ends.items()}
    r["K3"] = {"ok": x["weight 0"] == x["frozen loop"] and ends["weight 0"]["extra_terms"] in (0, 4) and len({e["init"] for e in ends.values()}) == 1, "ctrl": len({x["frozen loop"], x["hierars"], x["penalty1"], x["penalty10"]}) == 4, "runs": ends}
    noise = lambda where: [z + torch.randn(z.shape, generator=g, dtype=torch.float64) * where[:, None] for z in q]
    same = lambda zz: all(near(u, v) == 0 for u, v in zip(terms(*zz, t), (path, off)))
    r["K4"] = {"ok": same(noise(~L)), "ctrl": not same(noise(L))}
    W = R.boot_weights(RD.SCENES)
    o = ours(W)
    n3 = RD.mean([one(f"{STORED.format(seed=s)}@score", "alone", W) for s in (*SEEDS, 44)])["broken"]
    z = RD.load(f"{STORED.format(seed=42)}@score", "path")
    got = [round(v, 1) for v in (n3["point"], o["sample"]["broken"]["point"], o["vote"]["broken"]["point"])]
    r["K5"] = {"ok": got == [18.8, 12.5, 1.4], "ctrl": float((z["lab"] - z["v"]).sum()) == 0 and got[0] != got[1], "read": got, "interval": list(R.interval(n3["reps"]))}
    c = lambda d, lo, hi, gap=1.0, sd=((1, 2), (1, 2)): {"terramind": 10.0 + d, "ours": 10.0, "difference": d, "ci": [lo, hi], "over_gaps": abs(d) > gap, "largest_seed_gap": gap, "seeds": sd}
    low, same_, near_, high, unsure = c(-9, -11, -7), c(.5, -.5, 1.5), c(1, .5, 1.9), c(9, 7, 11), c(5, 1, 9, 6)
    five = {"less often than": low, "as rarely as": same_, "almost as rarely as": near_, "more often than": high, "not settled against": unsure}
    lv = {f"miou{k}": c(.2, -.5, .9) for k in (1, 2, 3)} | {"lead": c(34, 31, 37)}
    trio = lambda other=same_, **q: {f"{k}_L3": v for k, v in q.items()} | {k: other for k in q} | {f"{k}_both": other for k in q}      # the others never give the word
    sel = lambda a1, s1, a10, s10: {"plain": {"L3": 50.0, "share": 12.0}, "penalty1": {"L3": a1, "share": s1}, "penalty10": {"L3": a10, "share": s10}}
    case = lambda arm, plain, vote, sample, t=sel(49, 9, 48, 5): words(arm, trio(plain=plain, vote=vote | {"ours": 1.0}, sample=sample | {"ours": 9.0}) | lv, t)["sentence"]
    all25 = {(v, w): case("penalty10", low, five[v], five[w]) for v in five for w in five}
    begin = "With a penalty on impossible combinations (weight 10, chosen from 1 and 10; 10 is the strongest we tried)"
    head, free = begin + ", TerraMind-B's three heads contradict the tree ", ". The best path of the tree removes every contradiction of any model at no cost in training"
    tail, V, O1 = ". Without being given the tree, our vote of 8 reads 1.0% and one of our samples 9.0%; TerraMind-B's heads without the penalty read 10.0%" + free, "our coarse-to-fine vote of 8", "one of our coarse-to-fine samples"
    seen = {("less often than", "less often than"): head + f"less often than {V}" + tail, ("as rarely as", "less often than"): head + f"as rarely as {V} (within 2 points)" + tail,
            ("almost as rarely as", "less often than"): head + f"almost as rarely as {V} (within 2 points)" + tail, ("more often than", "less often than"): head + f"less often than {O1}, but more often than our vote of 8" + tail,
            ("more often than", "as rarely as"): head + f"as rarely as {O1} (within 2 points), but more often than our vote of 8" + tail,
            ("more often than", "almost as rarely as"): head + f"almost as rarely as {O1} (within 2 points), but more often than our vote of 8" + tail, ("more often than", "more often than"): head + f"more often than {O1}, and more often than our vote of 8" + tail,
            ("more often than", "not settled against"): head + f"more often than {V}; against {O1} it is not settled" + tail, ("not settled against", "less often than"): head + f"less often than {O1}; against our vote of 8 it is not settled" + tail,
            ("not settled against", "not settled against"): begin + " it is not settled whether TerraMind-B's three heads contradict the tree as rarely as our coarse-to-fine maps" + tail}
    got = {"plain": [against_plain(v) for v in (c(-5, -7, -3), c(5, 3, 7), c(-5, -7, -3, 6), c(1, -1, 3))], "ours": [against_ours(v) for v in (*five.values(), c(2.05, 1, 3.1), c(2.2, 1, 3.4), c(-1, -2, -.5, 3))],
           "accuracy": [accuracy(v) for v in (c(4, 3, 5), c(-4, -5, -3), c(2, 1, 3), c(4, 3, 5, 4.5), c(.2, -1, 1), c(.2, -1, 1, sd=((1, 5), (1, 2))), c(1, -2, 4))],
           "hierars": [case("hierars", v, high, high) for v in (low, high, c(1, -1, 3), c(-5, -7, -3, 6))], "penalty": {f"{k[0]} | {k[1]}": all25[k] for k in seen},
           "saves": [statements("hierars", {"score": x, "loss": y})[k] for x, y in ((lv | trio(plain=low, vote=high, sample=high), lv | trio(plain=high, vote=high, sample=high)),) for k in ("plain", "miou1", "sentence")]
           + [statements("penalty10", {s: lv | trio(plain=x, vote=high, sample=high) for s, x in (("score", low), ("loss", c(-8, -10, -6)))}, sel(49, 9, 48, 5))["sentence"]]}
    lo, hi, l3, ot = "1.0 against 10.0, -9.0 [-11.0, -7.0], seed gap 1.0", "19.0 against 10.0, +9.0 [+7.0, +11.0], seed gap 1.0", "44.0 against 10.0, +34.0 [+31.0, +37.0], seed gap 1.0", "10.5 against 10.0, +0.5 [-0.5, +1.5], seed gap 1.0"
    l1, three = "10.2 against 10.0, +0.2 [-0.5, +0.9], seed gap 1.0", lambda x: f"where L3 is wrong, {x}; beside it, among all wrong pixels, {ot}; on the pixels both get wrong, {ot}"
    rest = f"with it and in our vote of 8, {hi}; with it and in one of our samples, {hi}; L3 mIoU, with it and without it, {l1}; L3 mIoU, with it and in our vote of 8, {l3}"
    last = "which picks a valid path, makes the maps fit the tree"
    none = lambda gap, x: f"We did not find that HieraRS's loss makes TerraMind-B's three heads contradict each other less often ({x}); an effect below {gap} points, the distance between two seeds, could not have been found. In its method the last step, {last}"
    yes, no_ = "HieraRS's loss makes TerraMind-B's three heads contradict each other less often" + free, f"With HieraRS's loss TerraMind-B's three heads contradict each other more often. In its method only the last step, {last}"
    want = {"plain": ["less often", "more often", "less often, but within a seed gap: not a finding", "no difference found"],
            "ours": [*five, "not settled against", "more often than", "as rarely as"],
            "accuracy": ["higher", "lower", "higher, but under 3 points: not a finding", "higher, but within a seed gap: not a finding", "within 3 points"] + ["no difference found, and one of 3 points or more is not ruled out"] * 2,
            "hierars": [yes, no_, none("1.0", "11.0 against 10.0%, +1.0 [-1.0, +3.0]"), none("6.0", "5.0 against 10.0%, -5.0 [-7.0, -3.0]")], "penalty": {f"{k[0]} | {k[1]}": v for k, v in seen.items()},
            "saves": [f"less often | at the lowest-loss save: more often (best-scoring save: {three(lo)} || lowest-loss save: {three(hi)})", f"within 3 points (best-scoring save: {l1} || lowest-loss save: {l1})",
                      f"{yes} | at the lowest-loss save: {no_} (best-scoring save: with it and without it, {lo}; {rest} || lowest-loss save: with it and without it, {hi}; {rest})",
                      head + f"more often than {O1}, and more often than our vote of 8" + tail.replace("reads 1.0%", "reads 10.0%").replace("samples 9.0%", "samples 10.0%")
                      + f" (best-scoring save: with it and without it, {lo}; {rest} || lowest-loss save: with it and without it, 2.0 against 10.0, -8.0 [-10.0, -6.0], seed gap 1.0; {rest})"]}
    says = lambda t, w, x: f" {w} {x}" in t.replace("almost as", "almost_as") if w == "as rarely as" else f" {w} {x}" in t          # "as rarely as" is part of "almost as rarely as"
    fair = all(says(t, v, V) or (v == "more often than" and "more often than our vote of 8" in t) or (v == "not settled against" and ("against our vote of 8 it is not settled" in t or "it is not settled whether" in t)) for (v, _), t in all25.items()) \
        and all(says(t, w, O1) or (w == "not settled against" and ("samples it is not settled" in t or "it is not settled whether" in t)) for (v, w), t in all25.items() if v not in FEW)
    r["K6"] = {"ok": got == want and fair and len(set(all25.values())) == 13 and all(t.startswith(begin) and t.endswith(tail) for t in all25.values()), "ctrl": got["penalty"] != dict(zip(want["penalty"], [*want["penalty"].values()][::-1])) and got["ours"][0] != got["ours"][1],
               "different sentences of the penalty": len(set(all25.values())), "got": got}
    far_ = int(np.flatnonzero(R.P1 == 2)[0])                                  # five pixels: right, wrong in both, wrong in one, unlabelled
    t5 = np.array([1, 1, 1, 1, 0], np.uint8)
    u = masks((R.P1[t5], R.P2[t5], np.array([1, far_, far_, 1, far_])), t5)   # its L3 leaves the tree on pixels 2 and 3
    w = masks((np.array([1, 2, 1, 2, 1]), np.array([1, R.P2[far_], 1, 1, 1]), np.array([1, far_, 1, 1, 1])), t5)       # wrong on a valid path on 2, its L1 alone on 4
    r["K7"] = {"ok": [int(x) for x in shared(u, w)] == [1, 1, 0] and [[int(q.sum()) for q in m] for m in (u, w)] == [[2, 2, 2], [2, 1, 1]], "ctrl": [int(x) for x in shared(w, u)] == [1, 0, 1]}
    planted = ((49, 9, 48, 5), (49, 5, 48, 9), (49, 9, 47, 5), (47, 5, 49, 9), (40, 5, 41, 9), (49, 7, 49, 7), (40, 9, 41, 5))
    aside = lambda w, x, y, z: f". Weight {w} contradicted less on the selection crops ({x} against {y}%), but lost {z} points at L3 there and was not taken"
    cost = ". On the selection crops, at one seed, the penalty costs accuracy: 10.0 points at L3 with weight 1 and 9.0 with weight 10"
    adds = [choice_says(sel(*x), pick(sel(*x))) for x in planted]
    r["K8"] = {"ok": [pick(sel(*x)) for x in planted] == ["penalty10", "penalty1", "penalty1", "penalty10", "penalty10", "penalty1", "penalty10"]
               and adds == ["", "", aside(10, "5.0", "9.0", "3.0"), aside(1, "5.0", "9.0", "3.0"), cost + aside(1, "5.0", "9.0", "10.0"), "", cost]
               and case("penalty1", low, high, high, sel(49, 9, 47, 5)).endswith(free + adds[2]) and "strongest" not in case("penalty1", low, high, high, sel(49, 9, 47, 5)),
               "ctrl": pick(sel(49, 9, 47, 5), 5) == "penalty10" and choice_says(sel(49, 9, 47, 5), "penalty10") == "", "added to the sentence": adds}
    ok = all(v["ok"] and v["ctrl"] for v in r.values())
    TF.put(OUT / "gate.json", {"when": TF.now(), "ok": ok, "code_sha256": CODE, **r})
    print(json.dumps(r, indent=1), "\ngate", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("gate", "card", "train", "choose", "predict", "count", "read")}
    for n in ("card", "train", "predict"):
        p[n].add_argument("--expect-gpu", required=True)
    for n in ("train", "predict"):
        p[n].add_argument("--arm", choices=ARMS, required=True)
        p[n].add_argument("--seed", type=int, choices=SEEDS, default=42)
    p["predict"].add_argument("--save", choices=SAVES, default="score")
    p["predict"].add_argument("--split", choices=("val", "test"), required=True)
    for n in ("predict", "count", "read"):
        p[n].add_argument("--arms", choices=("hierars", "penalty"), nargs="+", default=[], required=n != "predict")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    return {"gate": cmd_gate, "card": cmd_card, "train": cmd_train, "choose": cmd_choose, "predict": cmd_predict, "count": cmd_count, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
