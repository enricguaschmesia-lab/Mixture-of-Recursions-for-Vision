#!/usr/bin/env python
"""Paper C: is our network consistent by nature? TerraMind-B's network and ours from random weights on reBEN, under the one recipe of
terramind_ft_same_reben.py, and how often their three heads contradict each other where the finest class (L3) is wrong (plan, Section 27).

  N,  O     TerraMind-B's network and ours, pretrained: stored, their rate 2e-5
  N0, O0    the same two networks from random weights, at 1e-4, the rate both random starts chose on MM-5B; a third seed only to confirm a lead of ours
  N1, O1    N and O once more, stopped after the first of their 14 epochs: with N and O, the line for "at equal accuracy"
  Nl, Ol    N's and O's stored runs at 4e-6 (seed 42), and
  Nr, Or    at 1e-4: Ol, Nl and Nr are less accurate than O and N for another reason, so they test the line
The loop, patches, decoders, loss, length, saves, maps and counts are the stored scripts', unchanged. New: the first weights, the early stop, the read.

    gate    [--only J1,..]                                        CPU, `mor`
    train   --arm N0|O0|N1|O1 --seed 42|43|44 --expect-gpu CARD   44 only once the read has asked for it
    plan                                                          CPU  the runs and test maps still to do, in order
    predict --who O0_s42 --save score|loss --expect-gpu CARD      the test patches; needs random_reben/reben_GO_TEST
    count   --data reben|mm5b                                     CPU  two processes: the two datasets' readers cannot share one
    read                                                          CPU  asks for the third seed (THIRD_SEED) if two show a lead of ours
J1 a random start holds none of its network's pretrained tensors, for both networks (control: the pretrained start holds all of them)
J2 the early stop leaves a finished run of one epoch, from the stored run's first weights and patches (control: the other seed's differ)
J3 every sentence comes out of planted numbers: every word, MM-5B's beside it, steady or not, two seeds or three (control: another case's do not match)
J4 networks whose share follows accuracy alone show no change at equal accuracy (control: as it is, they do); beyond the line, or off it by as much, nothing is shown
J5 the rule for a steady run, on the stored runs: ours and every pretrained run pass (control: TerraMind-B's random starts on MM-5B do not); what the
   read borrows from Section 21's control is what its stored numbers say
"""
import argparse
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
os.environ["TMFT_SAME_REBEN_OUT"] = os.environ.get("TMFT_RANDOM_OUT", str(BASE / "random_reben"))
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np                                                                    # noqa: E402
import terramind_ft_same_reben as SR                                                  # noqa: E402  (sets every folder to this script's)

OUT, SEEDS, SAVES = SR.OUT, (42, 43), ("score", "loss")
SAVE = {"score": "best-scoring weights", "loss": "lowest-loss weights"}
EPOCHS = {"reben": 14, "mm5b": 25}
NEAR, BEYOND = 2.63, 1.0                      # points: what 16.1 takes as noise between two rates; how far beyond the line a random start may lie
#: Section 21's control, MM-5B: how far accuracy alone moved the share where the less, or the more, accurate arm had fewer contradictions; % of pixels its arms got wrong
LESS, MORE, COVERED = 2.1, 1.0, (13, 32)
THIRD = "THIRD_SEED"                          # written by the read once two seeds show a lead of ours
A100 = BASE / "same" / "a100" / "runs"
#: arm -> (network, first weights, rate, the folder of the run); {} is the seed
REBEN = {"N": ("terramind", "stored", 2e-5, BASE / "runs" / "reben_tokens_all_upernet_lr2e-05_f10d4_s{}"), "O": ("ours", "stored", 2e-5, BASE / "same_reben/runs" / "ours_pretrained_lr2e-05_s{}"),
         "N0": ("terramind", "random", 1e-4, OUT / "runs" / "terramind_random_lr0.0001_s{}"), "O0": ("ours", "random", 1e-4, OUT / "runs" / "ours_random_lr0.0001_s{}"),
         "N1": ("terramind", "first", 2e-5, OUT / "runs" / "terramind_first_lr2e-05_s{}"), "O1": ("ours", "first", 2e-5, OUT / "runs" / "ours_first_lr2e-05_s{}"),
         "Nr": ("terramind", "link", 1e-4, OUT / "runs" / "terramind_pretrained_lr0.0001_s{}"), "Or": ("ours", "link", 1e-4, OUT / "runs" / "ours_pretrained_lr0.0001_s{}"),
         "Nl": ("terramind", "link", 4e-6, OUT / "runs" / "terramind_pretrained_lr4e-06_s{}"), "Ol": ("ours", "link", 4e-6, OUT / "runs" / "ours_pretrained_lr4e-06_s{}")}
LINKED = {"Nr": BASE / "runs" / "reben_tokens_all_upernet_lr0.0001_f10d4_s{}", "Or": BASE / "same_reben/runs" / "ours_pretrained_lr0.0001_s{}",
          "Nl": BASE / "runs" / "reben_tokens_all_upernet_lr4e-06_f10d4_s{}", "Ol": BASE / "same_reben/runs" / "ours_pretrained_lr4e-06_s{}"}
TESTS = ("Ol", "Nl", "Nr")                    # less accurate than O and N for another reason than an early stop (Or is as accurate as O)
MM5B = {"N": ("terramind", "stored", 2e-5, A100 / "terramind_pretrained_lr2e-05_s{}"), "O": ("ours", "stored", 1e-4, A100 / "ours_pretrained_lr0.0001_s{}"),
        "N0": ("terramind", "stored", 1e-4, A100 / "terramind_random_lr0.0001_s{}"), "O0": ("ours", "stored", 1e-4, A100 / "ours_random_lr0.0001_s{}")}
ARMS = {"reben": REBEN, "mm5b": MM5B}
COUNTS = {"reben": {"N": BASE / "counts_reben", "O": BASE / "same_reben/counts_reben"}, "mm5b": {k: BASE / "same/a100/counts" for k in MM5B}}
#: contradicting where L3 is wrong, %, best-scoring / lowest-loss weights: read before (19.6, 21.5), so they must come out again
KNOWN = {"reben": {"N": (13.4, 13.8), "O": (11.1, 11.3)}, "mm5b": {"N": (12.6, 12.1), "O": (8.9, 9.7), "N0": (12.2, 12.2), "O0": (13.0, 13.2)}}
CODE = hashlib.sha256((hashlib.sha256(Path(__file__).read_bytes()).hexdigest() + SR.CODE + "".join(hashlib.sha256((HERE / f).read_bytes()).hexdigest()
                      for f in ("terramind_ft_among_wrong.py", "terramind_ft_read.py", "terramind_ft_read_reben.py"))).encode()).hexdigest()
folder = lambda data, arm, s: Path(str(ARMS[data][arm][3]).format(s))
done = lambda data, arm, s: json.loads((folder(data, arm, s) / "done.json").read_text())


def seeds(data: str, arm: str) -> tuple:
    """4e-6 ran with one seed; the random starts on reBEN get a third one only once the read has asked for it."""
    return (42,) if arm in ("Nl", "Ol") else (*SEEDS, 44) if data == "reben" and arm in ("N0", "O0") and (OUT / THIRD).exists() else SEEDS


# -------------------------------------------------------------------------------------------------------- the runs
def swap(net: str, start: str, read: bool = False):
    """The one recipe's loop on reBEN with either network and either first weights. Returns the loop's module."""
    TF = SR.swap(read)
    import terramind_ft_reben as RB
    build = TF.build
    if net == "terramind":
        build, TF.forward = RB.build, RB.forward
    TF.build = lambda source, decoder, levels=(1, 2, 3), seed=42, pretrained=True: build(source, decoder, levels, seed, pretrained and start != "random")
    TF.run_name = lambda a: f"{net}_{start}_lr{a.lr:g}_s{a.seed}" + ("_smoke" if a.smoke else "")
    return TF


def gated() -> None:
    g = json.loads((OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the gate has not passed on this version")


class Stopped(Exception):
    pass


def cmd_train(a) -> int:
    net, start, lr, _ = REBEN[a.arm]
    if start not in ("random", "first"):
        raise SystemExit(f"{a.arm} is stored")
    if a.seed not in seeds("reben", a.arm):
        raise SystemExit("no third seed is asked for")
    if not a.smoke:
        gated()
    TF = swap(net, start)
    ns = argparse.Namespace(cmd="train", way="all", decoder="upernet", lr=lr, schedule="fixed", full=SR.FULL, decay=SR.DECAY, seed=a.seed, input="tokens", levels=[1, 2, 3],
                            checkpoint=False, smoke=a.smoke, repeat=False, die_after=1 if start == "first" else a.die_after, expect_gpu=a.expect_gpu, added_by=CODE)
    if start == "random":
        return TF.cmd_train(ns)
    rd = TF.RUNS / TF.run_name(ns)
    if (rd / "done.json").exists():
        print("done already")
        return 0
    if (rd / "last.pt").exists():                                             # an earlier attempt saved its epoch: the loop would train on
        return finish(TF, a, rd)

    def stop(rc):
        raise Stopped(rc)
    leave, os._exit = os._exit, stop                                          # the loop ends its process here, once the epoch is saved
    try:
        TF.cmd_train(ns)
        raise SystemExit("the loop did not stop after its first epoch")
    except Stopped:
        pass
    finally:
        os._exit = leave
    return finish(TF, a, rd)


def finish(TF, a, rd: Path) -> int:
    """A finished run of one epoch, if it was the stored run's own first epoch."""
    import torch
    z = torch.load(rd / "last.pt", map_location="cpu", weights_only=False)
    S, old = z["S"], done("reben", a.arm[0], a.seed)
    mean = lambda q: float(np.mean(list(q.values())))
    was, now = mean(old["miou"]["1"]), mean(S["miou"][1])
    same = {"first weights": z["init"] == old["init_sha256"], "patches": S["views"][0] == old["views"]["0"], "loop": z["code"] == old["code_sha256"],
            "score after epoch 1": bool(a.smoke) or abs(was - now) <= NEAR}
    f = rd / "best_e1.pt"
    r = {"run": rd.name, "cfg": z["cfg"], "when": TF.now(), "gpu": a.expect_gpu, "init_sha256": z["init"], "code_sha256": z["code"], "diverged": None, "stopped_after": 1,
         "best_file": f.name, "top_file": f.name, "best_sha256": TF.sha(f), "top_sha256": TF.sha(f), "as the stored run": same, "its score, the stored one": [now, was], **S}
    print(json.dumps({k: r[k] for k in ("run", "as the stored run", "its score, the stored one", "seconds")}), flush=True)
    if not all(same.values()):
        raise SystemExit("this is not the stored run's first epoch")
    TF.put(rd / "done.json", r)
    if not a.smoke:
        (rd / "last.pt").unlink()                                             # this run's own optimizer state
    return 0


def link() -> None:
    """The stored runs at 1e-4, under this folder, so that their maps are written here and not beside a frozen read's."""
    for k, src in LINKED.items():
        for s in seeds("reben", k):
            d, o = folder("reben", k, s), Path(str(src).format(s))
            d.mkdir(parents=True, exist_ok=True)
            q = json.loads((o / "done.json").read_text())
            for n in ("done.json", q["best_file"], q["top_file"]):
                if not (d / n).exists():
                    (d / n).symlink_to(o / n)


def runs_wanted() -> list:
    r = [("N0", s) for s in SEEDS] + [(k, s) for s in SEEDS for k in ("N1", "O1")] + [("O0", s) for s in SEEDS]
    return r + [(k, 44) for k in ("N0", "O0") if 44 in seeds("reben", k)]


def maps_wanted() -> list:
    """(arm, seed, save) of every set of test maps to draw; a run that came apart has none, a one-epoch run has one."""
    out = []
    for k in ("O0", "N0", "O1", "N1", "Ol", "Nl", "Or", "Nr"):
        for s in seeds("reben", k):
            if k in LINKED or not done("reben", k, s)["diverged"]:
                out += [(k, s, v) for v in (SAVES if REBEN[k][1] != "first" else ("score",))]
    return out


def cmd_plan(a) -> int:
    for k, s in runs_wanted():
        if not (folder("reben", k, s) / "done.json").exists():
            print(f"train --arm {k} --seed {s}")
            return 0
    link()
    for k, s, v in maps_wanted():
        if not (folder("reben", k, s) / f"maps_test_{v}" / "metadata.json").exists():
            print(f"predict --who {k}_s{s} --save {v}")
            return 0
    print("ALL")
    return 0


def cmd_predict(a) -> int:
    k, s = a.who.split("_s")
    if any(not (folder("reben", q, x) / "done.json").exists() for q, x in runs_wanted()):
        raise SystemExit("test maps are drawn once every run is finished")
    if (k, int(s), a.save) not in maps_wanted():
        raise SystemExit(f"no test map is planned for {a.who}, {a.save}")
    swap(REBEN[k][0], "stored", read=True)
    import terramind_ft_read as RD
    return RD.cmd_predict(argparse.Namespace(run=folder("reben", k, int(s)).name, split="test", save=a.save, draws=False, limit=0, expect_gpu=a.expect_gpu))


# ------------------------------------------------------------------------------------------------------- the counts
MEASURES = ("miou1", "miou2", "miou3", "agree", "right", "wrong_agree")


def cmd_count(a) -> int:
    """Per scene, arm, save and seed: labelled pixels; a level wrong; contradicting among them; L3 wrong; contradicting where L3 is wrong. And each
    arm's accuracy and agreement by the frozen reader's own counts."""
    if a.data == "reben":
        SR.swap(read=True)
    import terramind_ft_read as RD
    import terramind_ft_among_wrong as AW
    R, arms = RD.R, ARMS[a.data]
    v = R.test_views()
    scene, names = R.scene_index(v, np.arange(len(v)))
    truth, W, z, beside = np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r"), R.boot_weights(RD.SCENES), {}, {}
    for k in arms:
        for s in seeds(a.data, k):
            q = done(a.data, k, s)
            for sv in SAVES:
                if q["diverged"]:
                    continue
                sv_ = "score" if q.get("stopped_after") else sv
                if sv_ != sv:                                                 # one epoch, one set of weights
                    z[f"{k}|{sv}|{s}"], beside[f"{k}|{sv}|{s}"] = z[f"{k}|{sv_}|{s}"], beside[f"{k}|{sv_}|{s}"]
                    continue
                d, own = folder(a.data, k, s), COUNTS[a.data].get(k, OUT / "counts_reben")
                RD.TF.RUNS, RD.COUNTS, who = d.parent, own, f"{d.name}@{sv}"
                if own == OUT / "counts_reben":
                    RD.cmd_count(argparse.Namespace(who=who, ways="alone,wrong"))
                st = {w: RD.stats(RD.load(who, w), W) for w in ("alone", "wrong")}
                beside[f"{k}|{sv}|{s}"] = {m: float(st["alone"][m][0]) for m in MEASURES} | {"another patch, share of its own L3": float(st["wrong"]["miou3"][0] / max(st["alone"]["miou3"][0], 1e-9))}
                f, c = RD.ways(who)["alone"], np.zeros((len(names), 5))
                for i in range(len(v)):
                    t = np.asarray(truth[i])
                    w, x, w3 = AW.masks(f(i), t)
                    c[scene[i]] += ((t > 0).sum(), w.sum(), (w & x).sum(), w3.sum(), (w3 & x).sum())
                z[f"{k}|{sv}|{s}"] = c
                print(a.data, k, sv, s, f"L3 wrong {100 * c[:, 3].sum() / c[:, 0].sum():.1f}%, contradicting there {100 * c[:, 4].sum() / c[:, 3].sum():.1f}%", flush=True)
    np.savez(OUT / f"contradictions_{a.data}.npz", code=CODE, W=W, beside=json.dumps(beside), **z)
    return 0


# ---------------------------------------------------------------------------------------------------- the comparisons
mean_ = lambda q: float(np.mean(list(q.values())))


def drift(miou: dict) -> float:
    """The mean score on the selection patches after the last epoch, minus its mean over the three epochs before."""
    m = [mean_(miou[k]) for k in sorted(miou, key=int)]
    return m[-1] - float(np.mean(m[-4:-1]))


def share(c: np.ndarray, W: np.ndarray, top: int, below: int) -> np.ndarray:
    """Percent, first over all scenes, then per resampling."""
    return 100 * np.concatenate([[c[:, top].sum() / c[:, below].sum()], (W @ c[:, top]) / (W @ c[:, below])])


spread = lambda q: float(np.ptp([x[0] for x in q]))                                      # the seed gap; with three seeds, between the outer two


def compare(x: list, y: list) -> dict:
    """Two lists (one entry a seed) of values over the resamplings -> the first minus the second, its interval, the larger seed gap."""
    gap = max(spread(q) for q in (x, y))
    d = np.mean(x, 0) - np.mean(y, 0)
    lo, hi = np.percentile(d[1:], [2.5, 97.5])
    return {"first": float(np.mean(x, 0)[0]), "second": float(np.mean(y, 0)[0]), "difference": float(d[0]), "ci": [float(lo), float(hi)], "gap": float(gap), "seeds": [[float(q[0]) for q in p] for p in (x, y)]}


def word(c: dict) -> str:
    """Section 21's: an interval off 0 and a difference larger than the seed gaps."""
    side = 1 if c["ci"][0] > 0 else -1 if c["ci"][1] < 0 else 0
    return {0: "none", 1: "more", -1: "fewer"}[side if abs(c["difference"]) > c["gap"] else 0]


def on_line(e0, end, first) -> tuple:
    """The pretrained network's share at the random start's own error: on the line from (error, share) at its end to the same after its first epoch.
    Off the line the nearer end counts; the second value says by how many points of error the random start lies beyond it."""
    run = first[0] - end[0]
    t = np.clip(np.where(np.abs(run) > 1e-12, (e0 - end[0]) / np.where(np.abs(run) > 1e-12, run, 1), 0), 0, 1)
    at = end[0] + t * run
    return end[1] + t * (first[1] - end[1]), float((e0 - at)[0])


def comparisons(z: dict, sv: str, W: np.ndarray, usable: dict) -> dict:
    """The differences of one save; an arm that cannot be used takes its comparisons with it."""
    have = lambda k: sorted(int(q.rsplit("|", 1)[1]) for q in z if q.startswith(f"{k}|{sv}|"))
    c = lambda k: [share(z[f"{k}|{sv}|{s}"], W, 4, 3) for s in have(k)]
    e = lambda k: [share(z[f"{k}|{sv}|{s}"], W, 3, 0) for s in have(k)]
    out, tests, ok = {}, {}, lambda *ks: all(usable.get(k, False) for k in ks)

    def line(k: str, errors: list) -> tuple:
        """Network k's pretrained share at these errors, on the line of each of its two seeds; and the farthest that one of them lies beyond one."""
        q = [[on_line(x, (e1, c1), (e2, c2)) for x in errors] for e1, c1, e2, c2 in zip(e(k), c(k), e(f"{k}1"), c(f"{k}1"))]
        return [np.mean([v for v, _ in r], 0) for r in q], max((b for r in q for _, b in r), key=abs)
    if ok("O0", "N0"):
        out["random"] = compare(c("O0"), c("N0"))
    if ok("O0", "N"):
        out["against pretrained"] = compare(c("O0"), c("N"))
    for k in ("O", "N"):
        if ok(f"{k}0", k):
            out[f"{k} as it is"] = compare(c(f"{k}0"), c(k))
        if ok(f"{k}0", k, f"{k}1"):
            ref, far = line(k, e(f"{k}0"))
            out[f"{k} at equal accuracy"] = compare(c(f"{k}0"), ref) | {"beyond the line": far}
        if ok(f"{k}r", f"{k}0"):
            out[f"{k} at one rate"] = compare(c(f"{k}0"), c(f"{k}r"))
    if ok("O0", "O", "N0", "N"):
        out["the two changes"] = compare(*[[np.mean(c(f"{k}0"), 0) - np.mean(c(k), 0)] for k in ("O", "N")]) | {"gap": max(spread(c(k)) for k in ("O0", "O", "N0", "N"))}
    for t in TESTS:
        if ok(t, t[0], f"{t[0]}1"):
            for s, x, y in zip(have(t), e(t), c(t)):
                ref, far = line(t[0], [x])
                tests[f"{t} {s}"] = {"off the line": float(y[0] - np.mean([q[0] for q in ref])), "beyond the line": far}
    wrong = {k: float(np.mean([x[0] for x in e(k)])) for k in ("N", "O", "N0", "O0", "N1", "O1", "Nl", "Ol", "Nr", "Or") if ok(k)}
    return {"differences": out, "L3 wrong, %": wrong, "line": {"networks": tests, "largest": max((abs(q["off the line"]) for q in tests.values()), default=None)},
            "random seeds": min(len(have(k)) for k in ("O0", "N0"))}


# ----------------------------------------------------------------------------------------------------- the sentences
WHO = {"O": "our network", "N": "TerraMind-B's network"}
NAMES = {"random": "both from random weights", "against pretrained": "ours from random weights, TerraMind-B's pretrained", "O as it is": f"what pretraining changes in {WHO['O']}",
         "N as it is": f"what pretraining changes in {WHO['N']}", "the two changes": "the two pretrainings"}
OURS = {"random": ("fewer", "ON"), "against pretrained": ("fewer", "O"), "O as it is": ("more", "O"), "N as it is": (None, "N"), "the two changes": ("more", "ON")}      # the word in our favour; the random starts in it
CHANCE = "- *By chance* (simulated, `random_rule/seeds.py`): where there is no difference, two seeds show \"fewer\" in 6 to 14 of 100 cases, and \"more\" as often. The third seed guards only a lead of our network from random weights: 2 to 4 of 100 at one save, at most 8 at either of the two. Every other \"fewer\" or \"more\" here rests on two seeds."
cap = lambda t: t[0].upper() + t[1:]
side = lambda c: 1 if c["ci"][0] > 0 else -1 if c["ci"][1] < 0 else 0
size = lambda c, points=False: (f"{c['first']:+.1f} against {c['second']:+.1f} points" if points else f"{c['first']:.1f} against {c['second']:.1f}%") + \
    f", {c['difference']:+.1f} [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}], seed gap {c['gap']:.1f}"


def way(c: dict) -> str:
    """The two changes in words, by their signs: from random to pretrained weights, ours against TerraMind-B's."""
    return {"more": "fall by more" if c["first"] > 0 else "rise by less", "fewer": "fall by less" if c["second"] > 0 else "rise by more", "none": "none"}[word(c)]


def beside_mm(key: str, c: dict, mm) -> str:
    """MM-5B's word at the same save, in the same sentence: it was seen first, so nothing on reBEN is said without it."""
    if mm is None:
        return ""
    w, m, (good, arms) = word(c), mm[0].get(key), OURS[key]
    if m is None:
        return ", with no reading on MM-5B"
    only = ", where it is only described" if m == good and any(f"{k}0" in mm[1] for k in arms) else ""
    if key == "the two changes" and w == m != "none" and way(c) != mm[2]:
        return f", while on MM-5B they {mm[2]} in ours{only}"
    if w == m:
        return f", as on MM-5B{only}"
    if w != "none":
        return ", while on MM-5B no difference was found" if m == "none" else ", the opposite of MM-5B"
    if side(c) == 0:
        return "; what we saw on MM-5B did not come out again"
    return f"; the direction is {'that of MM-5B' if (side(c) > 0) == (m == 'more') else 'the opposite of that on MM-5B'}, but the seeds do not settle it"


def edge(c: dict) -> str:
    """No difference found although the interval is off 0: said, so that nobody takes it for a zero."""
    return " The interval is off 0, but the difference is no larger than the gap between the seeds of one arm." if word(c) == "none" and side(c) else ""


def lean(c: dict, a: str, b: str, E: dict) -> str:
    """A difference that accuracy alone made in Section 21's control, whichever of the two is the more accurate."""
    less = (E[a] > E[b]) == (c["difference"] < 0)                             # the one with fewer contradictions gets more pixels wrong
    most = LESS if less else MORE
    return "" if word(c) == "none" or round(abs(c["difference"]), 1) > most else \
        f" The one with fewer contradictions is also the {'less' if less else 'more'} accurate, and accuracy alone moved this share by up to {most:.1f} points that way (Section 21)."


def equal(C: dict, k: str):
    """At equal accuracy: None without a line, "beyond" it, or the word. A difference no larger than the line's own error is none."""
    q, off = C["differences"].get(f"{k} at equal accuracy"), C["line"]["largest"]
    if q is None:
        return None
    if abs(q["beyond the line"]) > BEYOND:
        return "beyond"
    return "none" if off is None or abs(q["difference"]) <= off else word(q)


def statements(C: dict, rough: tuple, data: str, mm=None, asked=()) -> dict:
    """One save's sentences. rough: the random starts whose score was not steady at the end; mm: MM-5B's words at this save, its rough random starts and
    how its two changes differ; asked: the comparisons in which two seeds had shown a lead of ours, once the third has run."""
    D, E, on, n, out = C["differences"], C["L3 wrong, %"], {"reben": "on reBEN", "mm5b": "on MM-5B"}[data], EPOCHS[data], {}

    def say(key: str, fact: str, then: str, numbers: str, then_ours=False) -> None:
        """The fact with MM-5B's beside it; what follows from it; the notes; the numbers. In our favour it is only described if a random start was not
        steady at the end or, for a lead, has two seeds."""
        c, (good, arms) = D[key], OURS[key]
        ours, lead = word(c) == good, key in ("random", "against pretrained")
        who = [WHO[k] for k in arms if f"{k}0" in rough]
        why = [f"the score of {' and of '.join(who)} from random weights was not steady at the end, so more training could change this"] if who else []
        if ours and lead and C["random seeds"] < 3:
            why.append("two seeds do not carry a lead, and " + (f"the third of {' and of '.join(C['third lost'])} came apart or did not use its input" if C.get("third lost") else "a third of both random starts has not run"))
        t = f"{fact} {on}{beside_mm(key, c, mm)}."
        if ours and why:
            t += f" This is only described: {'; '.join(why)}."
        elif then_ours and why:
            t += f"{then[:-1]}, but this is only described: {'; '.join(why)}."
        else:
            t += then + "".join(f" {cap(x)}." for x in why)
        if key in asked and not ours:
            t += " With two seeds our network had contradicted itself less here; the third did not confirm it."
        out[NAMES[key]] = f"{t}{edge(c)}{lean(c, 'O0', 'N0' if key == 'random' else 'N', E) if lead else ''} ({numbers})"
    both_wrong = lambda a, b: f"; L3 wrong in {E[a]:.1f} against {E[b]:.1f}% of the labelled pixels"
    left = lambda c: f" A lead of up to {-c['ci'][0]:.1f} points is not ruled out." if round(-c["ci"][0], 1) > 0 else ""

    # 1. does our network keep its lead without its pretrained weights?
    if c := D.get("random"):
        w = word(c)
        say("random", {"fewer": f"After {n} epochs from random weights, too, our network contradicts itself less than TerraMind-B's", "none": f"After {n} epochs from random weights we found no difference between the two networks",
                       "more": f"After {n} epochs from random weights our network contradicts itself more than TerraMind-B's"}[w],
            {"fewer": f" So {on} its lead does not rest on its pretrained weights alone.", "none": f" That our network is consistent by nature is not shown.{left(c)}", "more": " Its lead appears only with its pretrained weights."}[w],
            f"ours against TerraMind-B's: {size(c)}{both_wrong('O0', 'N0')}")
    if c := D.get("against pretrained"):
        w = word(c)
        say("against pretrained", {"fewer": f"After {n} epochs from random weights our network contradicts itself less than pretrained TerraMind-B", "none": f"Without its pretrained weights, after {n} epochs, we find no lead of our network over pretrained TerraMind-B",
                                   "more": f"Without its pretrained weights, after {n} epochs, our network contradicts itself more than pretrained TerraMind-B"}[w], left(c) if w == "none" else "", f"{size(c)}{both_wrong('O0', 'N')}")

    # 2. what does pretraining change?
    for k in "ON":
        if c := D.get(f"{k} as it is"):
            w, v, q = word(c), equal(C, k), D.get(f"{k} at equal accuracy")
            far = q and abs(q["beyond the line"])
            may = ", so accuracy may explain it" if w == "more" else ""
            then = {None: "" if w == "none" else f" At equal accuracy this was not tested{may}.", "beyond": f" At equal accuracy this was not tested: a seed of the random start lies {far or 0:.1f} points of wrong pixels beyond the line{may}.",
                    w: " At equal accuracy we found no difference either." if w == "none" else " This holds at equal accuracy too."}.get(v)
            if then is None:
                then = f" At equal accuracy the random start contradicts itself {'more' if v == 'more' else 'less'}." if w == "none" else f" At equal accuracy this is not shown{may}." if v == "none" else " At equal accuracy it is the other way round."
            numbers = f"random against pretrained: {size(c)}{both_wrong(f'{k}0', k)}"
            if q:
                off = C["line"]["largest"]
                numbers += f"; at equal accuracy {size(q)}, the random start at most {far:.1f} points beyond the line, networks that test the line " + ("missing" if off is None else f"up to {off:.1f} points off it")
            say(f"{k} as it is", {"more": f"{cap(WHO[k])} contradicts itself less with its pretrained weights than after {n} epochs from random ones", "none": f"We found no difference between {WHO[k]} with its pretrained weights and after {n} epochs from random ones",
                                  "fewer": f"{cap(WHO[k])} contradicts itself more with its pretrained weights than after {n} epochs from random ones"}[w], then, numbers, then_ours=k == "O" and w == "none" and v == "more")
    if c := D.get("the two changes"):
        say("the two changes", f"We found no difference between what the pretrained weights change in the two networks, against {n} epochs from random ones," if word(c) == "none" else
            f"From random weights (after {n} epochs) to pretrained ones, contradictions {way(c)} in our network than in TerraMind-B's", "", f"random minus pretrained, ours against TerraMind-B's: {size(c, True)}")
    return {v: out.get(v, "nothing is said: a random start came apart or did not use its input") for v in NAMES.values()}


both = lambda a, b: a if a == b else f"{a}\n  - *With the {SAVE['loss']}:* {b}"


# --------------------------------------------------------------------------------------------------------- the read
def healthy(data: str, k: str, s: int, beside: dict) -> bool:
    return not done(data, k, s)["diverged"] and all(beside[f"{k}|{sv}|{s}"]["another patch, share of its own L3"] < 0.5 for sv in SAVES)


def counted(data: str, k: str, lost: list) -> tuple:
    """The seeds that are read. If one of the two third seeds is lost, both arms go back to their first two."""
    return tuple(s for s in seeds(data, k) if not (lost and s == 44))


def usable(data: str, beside: dict, lost: list) -> tuple:
    """Which arms can be read; the random starts whose score was not steady at the end; by how much each seed moved there."""
    ok, rough, moved = {}, [], {}
    for k in ARMS[data]:
        d = [done(data, k, s) for s in counted(data, k, lost)]
        ok[k] = all(healthy(data, k, s, beside) for s in counted(data, k, lost))
        if k in ("N0", "O0") and ok[k]:
            moved[k] = [drift(q["miou"]) for q in d]
            if max(map(abs, moved[k])) > NEAR:
                rough.append(k)
    return ok, tuple(rough), moved


def sound(data: str) -> None:
    """Every run saw the token arm's patches, on one version of the loop; the third seed's two runs, each other's."""
    arms = {s: [k for k in ARMS[data] if s in seeds(data, k)] for s in (*SEEDS, 44)}
    for s, ks in arms.items():
        if not ks:
            continue
        q = {k: done(data, k, s) for k in ks}
        ref = q["N"] if s in SEEDS else max(q.values(), key=lambda x: len(x["views"]))
        for k, x in q.items():
            if x["code_sha256"] != ref["code_sha256"] or any(x["views"][e] != ref["views"][e] for e in x["views"]) or (len(x["views"]) != len(ref["views"]) and not x["diverged"] and not x.get("stopped_after")):
                raise SystemExit(f"the read is invalid: {data} {k}, seed {s}: other patches, or another version of the loop")
    first = [done(data, ks[0], s)["views"]["0"] for s, ks in arms.items() if ks]
    if len(set(first)) != len(first):
        raise SystemExit("the read is invalid: two seeds saw the same patches")


def cmd_read(a) -> int:
    import shutil
    res, asked = {}, json.loads((OUT / THIRD).read_text()) if (OUT / THIRD).exists() else []
    for data in ("mm5b", "reben"):
        sound(data)
        z = dict(np.load(OUT / f"contradictions_{data}.npz"))
        if str(z.pop("code")) != CODE:
            raise SystemExit("counted by another version")
        W, beside = z.pop("W"), json.loads(str(z.pop("beside")))
        if {k.split("|", 1)[0] + k[-3:] for k in z} != {f"{k}|{s}" for k in ARMS[data] for s in seeds(data, k) if not done(data, k, s)["diverged"]}:
            raise SystemExit(f"the read is invalid: {data}: other runs were counted than those that are there")
        for k, want in KNOWN[data].items():
            got = tuple(round(float(np.mean([100 * z[f"{k}|{sv}|{s}"][:, 4].sum() / z[f"{k}|{sv}|{s}"][:, 3].sum() for s in SEEDS])), 1) for sv in SAVES)
            if got != want:
                raise SystemExit(f"the read is invalid: {data} {k} reads {got}, stored {want}")
        lost = [k for k in ("O0", "N0") if 44 in seeds(data, k) and not healthy(data, k, 44, beside)]
        z = {k: v for k, v in z.items() if not (lost and k.endswith("|44"))}
        S = {k: counted(data, k, lost) for k in ARMS[data]}
        ok, rough, moved = usable(data, beside, lost)
        C = {sv: comparisons(z, sv, W, ok) | {"third lost": [WHO[k[0]] for k in lost]} for sv in SAVES}
        mm = {sv: None if data == "mm5b" else ({k: word(c) for k, c in q.items()}, res["mm5b"]["not steady"], way(q["the two changes"]) if "the two changes" in q else None) for sv in SAVES for q in [res.get("mm5b", {"saves": {sv: {"differences": {}}}})["saves"][sv]["differences"]]}
        res[data] = {"usable": ok, "not steady": rough, "last epoch minus the three before": moved, "saves": C, "beside": beside,
                     "words": {sv: statements(C[sv], rough, data, mm[sv], [k for k, v in asked if v == sv] if data == "reben" else ()) for sv in SAVES},
                     "seeds": S,
                     "epochs of the saves": {k: [[int(done(data, k, s)[f][6:-3]) for f in ("top_file", "best_file")] for s in S[k]] for k in ("N0", "O0") if ok[k]},
                     "table": {f"{k}|{sv}": [[float(share(z[f"{k}|{sv}|{s}"], W, *q)[0]) for s in S[k]] for q in ((3, 0), (4, 3), (2, 1))] for k in ARMS[data] if ok[k] for sv in SAVES}}
    re = res["reben"]
    lead = [(k, sv) for sv in SAVES for k in ("random", "against pretrained") if (c := re["saves"][sv]["differences"].get(k)) and word(c) == "fewer" and not any(f"{x}0" in re["not steady"] for x in OURS[k][1])]
    TF_put(OUT / "read.json", {"code_sha256": CODE, "a lead after two seeds": asked or lead, **res})
    name = {"N": "TerraMind-B, pretrained", "O": "ours, pretrained", "N0": "TerraMind-B, random weights", "O0": "ours, random weights", "N1": "TerraMind-B, pretrained, after one epoch", "O1": "ours, pretrained, after one epoch",
            "Nr": "TerraMind-B, pretrained, at 1e-4", "Or": "ours, pretrained, at 1e-4", "Nl": "TerraMind-B, pretrained, at 4e-6", "Ol": "ours, pretrained, at 4e-6"}
    md = ["# Both networks from random weights: how often do three heads contradict each other where L3 is wrong? (plan, Section 27; a further look at these test patches)"]
    md += ["", "**Two seeds show a lead of our network, so both random starts get a third. No lead is written before that.**"] if lead and not asked else []
    for data, title in (("reben", "reBEN, the test"), ("mm5b", "MM-5B, seen first (21.5)")):
        r = res[data]
        md += ["", f"## {title}", ""] + [f"- **{k}:** {both(x, r['words']['loss'][k])}" for k, x in r["words"]["score"].items()]
        md += ["- *Steady at the end?* The last epoch's score minus the mean of the three before, by seed: " + "; ".join(f"{name[k]} {' / '.join(f'{x:+.1f}' for x in v)}" for k, v in r["last epoch minus the three before"].items()) +
               f" (steady: within {NEAR}). This says neither that {EPOCHS[data]} epochs are enough, since the rate falls to 0 over the last ones, nor anything about the {SAVE['loss']}. Epochs of the two saves (best-scoring, lowest-loss): " +
               "; ".join(f"{name[k]} {' / '.join(f'{x}, {y}' for x, y in v)}" for k, v in r["epochs of the saves"].items()) + "."]
        out = [k for k in ARMS[data] if any(r["saves"][sv]["L3 wrong, %"].get(k, 0) > COVERED[1] for sv in SAVES)]
        md += [f"- *What accuracy alone does to this share* is known for {COVERED[0]} to {COVERED[1]}% of the pixels wrong (Section 21, MM-5B). " + (f"Beyond that: {'; '.join(name[k] for k in out)}." if out else "All networks here lie within it.")]
        if data == "reben":
            md += [f"- *The line behind \"at equal accuracy\", {SAVE[sv]}:* networks less accurate for another reason lie off it by " + ("; ".join(f"{name[k.split()[0]]}, seed {k.split()[1]}: {q['off the line']:+.1f}" for k, q in r["saves"][sv]["line"]["networks"].items()) or "(none can be read)") + " points. For our network this is one seed." for sv in SAVES]
            md += [f"- *The rate, beside, decides nothing:* random weights against pretrained ones, both at 1e-4, {SAVE[sv]}: " + "; ".join(f"{WHO[k]} {size(c)}" for k in "ON" for c in [r["saves"][sv]["differences"].get(f"{k} at one rate")] if c) for sv in SAVES]
            md += ["- *The rate of the random starts was not searched here:* both chose 1e-4 on MM-5B, out of 2e-5, 1e-4 and 5e-4."]
            md += [CHANCE]
        for sv in SAVES:
            md += ["", f"**{SAVE[sv].capitalize()}, by seed ({' / '.join(map(str, r['seeds']['O0']))})**", "", "| Arm | L3 wrong, % | contradicting where L3 is wrong, % | among all wrong pixels, % | mIoU L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % |", "|---" * 10 + "|"]
            for k in ARMS[data]:
                if r["usable"][k]:
                    b, t = [r["beside"][f"{k}|{sv}|{s}"] for s in r["seeds"][k]], r["table"][f"{k}|{sv}"]
                    md += [f"| {name[k]} | " + " | ".join(" / ".join(f"{x:.1f}" for x in q) for q in t) + " | " + " | ".join(" / ".join(f"{x[m]:.{3 if m == 'agree' else 1}f}" for x in b) for m in MEASURES) + " |"]
                else:
                    md += [f"| {name[k]} | cannot be read |" + " |" * 8]
    (OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if lead and not asked:
        for x in ("json", "md"):
            shutil.copy(OUT / f"read.{x}", OUT / f"read_two_seeds.{x}")
        TF_put(OUT / THIRD, lead)
        print("A THIRD SEED IS ASKED FOR:", lead)
    return 0


def TF_put(f: Path, x) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix(".tmp").write_text(json.dumps(x, indent=1))
    f.with_suffix(".tmp").replace(f)


# --------------------------------------------------------------------------------------------------------- the gate
def j1() -> dict:
    """Trainable tensors with more than one dimension: biases and norms start at 0 and 1 in any network."""
    import torch
    out = {}
    for net in ("ours", "terramind"):
        state = lambda start: {k: v.detach().clone() for k, v in swap(net, start).build("tokens", "upernet", (1,), 42).encoder.named_parameters() if v.requires_grad and v.dim() > 1}
        a, b = state("stored"), state("random")
        w = {k: v for k, v in swap(net, "stored").build("tokens", "upernet", (1,), 43).encoder.named_parameters()}      # another seed, the same pretrained tensors
        same = lambda x, y: sum(bool(torch.equal(x[k], y[k])) for k in a)
        out[net] = {"tensors": len(a), "random against pretrained, equal": same(a, b), "pretrained against pretrained, equal": same(a, w)}
        out[net]["ok"] = out[net]["random against pretrained, equal"] == 0 and out[net]["pretrained against pretrained, equal"] == len(a) > 50
    return {"ok": all(q["ok"] for q in out.values()), "ctrl": all(q["pretrained against pretrained, equal"] > 0 for q in out.values()), **out}


def j2() -> dict:
    import shutil
    out = {}
    for arm in ("N1", "O1"):
        d = OUT / "runs" / (folder("reben", arm, 42).name + "_smoke")
        shutil.rmtree(d, ignore_errors=True)                                  # this check's own short run
        cmd_train(argparse.Namespace(arm=arm, seed=42, smoke="cpu", die_after=0, expect_gpu="cpu"))
        q, old, other = json.loads((d / "done.json").read_text()), done("reben", arm[0], 42), done("reben", arm[0], 43)
        out[arm] = {"epochs": len(q["hist"]), "as the stored run": q["as the stored run"], "file": q["top_file"] == q["best_file"] == "best_e1.pt" and (d / "best_e1.pt").exists(),
                    "other seed differs": other["init_sha256"] != q["init_sha256"] and other["views"]["0"] != q["views"]["0"]}
        out[arm]["ok"] = out[arm]["epochs"] == 1 and all(q["as the stored run"].values()) and out[arm]["file"] and old["init_sha256"] == q["init_sha256"]
        shutil.rmtree(d)
    return {"ok": all(q["ok"] for q in out.values()), "ctrl": all(q["other seed differs"] for q in out.values()), **out}


def planted(w: str, at: float = 12.0) -> dict:
    d, ci, gap = {"more": (4.0, [3.0, 5.0], 0.5), "fewer": (-4.0, [-5.0, -3.0], 0.5), "none": (0.3, [-1.0, 1.6], 0.5), "gap+": (2.0, [1.0, 3.0], 2.5), "gap-": (-2.0, [-3.0, -1.0], 2.5)}[w]
    return {"first": at + d, "second": at, "difference": d, "ci": ci, "gap": gap, "seeds": [[0, 0], [0, 0]]}


def case(words: dict, v=None, n=2, E=None) -> dict:
    """One save's made-up comparisons; v: the word at equal accuracy, or "beyond" the line, or "line": no farther off it than the networks that test it."""
    D = {k: planted(w) for k, w in words.items()}
    if v:
        D |= {f"{k} at equal accuracy": planted("more" if v in ("beyond", "line") else v) | {"beyond the line": -1.3 if v == "beyond" else 0.9} for k in "ON"}
    return {"differences": D, "L3 wrong, %": E or {"N": 33.8, "O": 33.6, "N0": 42.0, "O0": 41.0}, "line": {"networks": {}, "largest": 4.5 if v == "line" else 1.0}, "random seeds": n}


def misses(s: str, key: str, w: str, v, m, rough: tuple, rough_mm: tuple, n: int, data: str) -> list:
    """What this sentence lacks, or should not hold, by a table of its own. w: the planted word; m: MM-5B's, or "no reading"."""
    real, ours, arms = {"gap+": "none", "gap-": "none"}.get(w, w), {"random": "fewer", "against pretrained": "fewer", "O as it is": "more", "the two changes": "more"}.get(key), {"O as it is": "O", "against pretrained": "O", "N as it is": "N"}.get(key, "ON")
    fact = {"random": {"fewer": "contradicts itself less than TerraMind-B's", "none": "no difference between the two networks", "more": "contradicts itself more than TerraMind-B's"},
            "against pretrained": {"fewer": "contradicts itself less than pretrained", "none": "we find no lead of our network", "more": "contradicts itself more than pretrained"},
            "the two changes": {"fewer": "fall by less in our network", "none": "no difference between what the pretrained weights change", "more": "fall by more in our network"}}.get(key) or \
        {"fewer": f"{'Our' if key[0] == 'O' else 'TerraMind-B' + chr(39) + 's'} network contradicts itself more with its pretrained", "none": f"no difference between {'our' if key[0] == 'O' else 'TerraMind-B' + chr(39) + 's'} network with", "more": f"{'Our' if key[0] == 'O' else 'TerraMind-B' + chr(39) + 's'} network contradicts itself less with its pretrained"}
    beside = {"as on MM-5B": m == real, "no reading on MM-5B": m == "no reading", "while on MM-5B no difference was found": m == "none" != real, "the opposite of MM-5B.": real != "none" and {m, real} == {"more", "fewer"},
              "did not come out again": w == "none" and m in ("more", "fewer"), "the direction is that of MM-5B": (w, m) in (("gap+", "more"), ("gap-", "fewer")), "the opposite of that on MM-5B": (w, m) in (("gap+", "fewer"), ("gap-", "more")),
              "MM-5B, where it is only described": m == real == ours and any(f"{k}0" in rough_mm for k in arms)}
    late, few = any(f"{k}0" in rough for k in arms), key in ("random", "against pretrained") and n < 3
    fact_ours, second = real == ours, key == "O as it is" and real == "none" and v == "more"
    text = s.split(" (")[0] if key != "the two changes" else s
    equal_ = {"holds at equal accuracy too": v == real != "none", "At equal accuracy we found no difference either": real == "none" and v in ("none", "gap+", "line"), "was not tested": v == "beyond" or (v is None and real != "none"),
              "is not shown": real != "none" and v in ("none", "gap+", "line"), "the other way round": {v, real} == {"more", "fewer"}, "At equal accuracy the random start contradicts itself more": real == "none" and v == "more",
              "At equal accuracy the random start contradicts itself less": real == "none" and v == "fewer", "so accuracy may explain it": real == "more" and v in (None, "beyond", "none", "gap+", "line")} if "as it is" in key else {}
    described = fact_ours and (late or few)
    want = {x: y == real for y, x in fact.items()} | {x: y for x, y in beside.items() if data == "reben"} | {x: y and not described for x, y in equal_.items()} | \
        {"This is only described": described, "but this is only described": second and late, "was not steady at the end": late, "two seeds do not carry a lead": fact_ours and few, "The interval is off 0": w in ("gap+", "gap-"),
         f"{14 if data == 'reben' else 25} epochs": True, "does not rest on its pretrained weights alone": key == "random" and fact_ours and not described, "appears only with its pretrained weights": (key, real) == ("random", "more"),
         "consistent by nature is not shown": (key, real) == ("random", "none"), "is not ruled out": key in ("random", "against pretrained") and real == "none" and w != "gap+"}
    bad = [x for x, y in want.items() if (x in text if x not in ("is not shown",) else x in text.replace("by nature is not shown", "")) != y]
    if data == "reben" and not any(x in s.split(". ")[0] + "." for x, y in beside.items() if y):
        bad.append("MM-5B is not in the first sentence")
    return bad + (["MM-5B beside itself"] if data == "mm5b" and any(x in text for x in beside) else [])


def j3() -> dict:
    """Every word of every comparison, with MM-5B's beside it, steady or not, two seeds or three, against a table of its own."""
    bad, n, crossed = [], 0, []
    for data, key, w, m, rough, rough_mm, k in itertools.product(("reben", "mm5b"), OURS, ("more", "fewer", "none", "gap+", "gap-"), ("no reading", "more", "none", "fewer"), ((), ("N0",), ("O0",), ("N0", "O0")), ((), ("N0",), ("O0",)), (2, 3)):
        if data == "mm5b" and (m != "none" or rough_mm):
            continue
        for v in (None, "more", "none", "fewer", "gap+", "beyond", "line") if "as it is" in key else (None,):
            mm = None if data == "mm5b" else ({} if m == "no reading" else {key: m}, rough_mm, {"more": "fall by more", "fewer": "fall by less"}.get(m))
            s = statements(case({key: w}, v, k), rough, data, mm)[NAMES[key]]
            q = misses(s, key, w, v, m, rough, rough_mm, k, data)
            n += 1
            bad += [(key, w, v, m, rough, rough_mm, k, data, q, s)] if q else []
            crossed.append(bool(misses(s, key, {"more": "fewer", "fewer": "none"}.get(w, "more"), v, m, rough, rough_mm, k, data)))
    one = lambda key, w, asked=(), n=3, E=None, d=None: statements({**case({key: w}, None, n, E), **({} if d is None else {"differences": {key: planted(w) | {"difference": d, "ci": [d - 0.4, d + 0.4]}}})}, (), "reben", ({key: "none"}, (), None), asked)[NAMES[key]]
    two = lambda x, y, mm=None: (lambda c: statements({**case({}), "differences": {"the two changes": c}}, (), "reben" if mm else "mm5b", mm)[NAMES["the two changes"]])({"first": x, "second": y, "difference": x - y, "ci": [x - y - 0.5, x - y + 0.5], "gap": 0.3})
    less, more = {"N": 34, "O": 34, "N0": 40, "O0": 44}, {"N": 34, "O": 34, "N0": 44, "O0": 40}
    rest = {"the third seed did not confirm a lead": all(("did not confirm it" in one(k, w, a)) == (w != "fewer" and bool(a)) for k in ("random", "against pretrained") for w in ("more", "fewer", "none") for a in ((), (k,))),
            "a small lead of the less accurate one": "also the less accurate" in one("random", "fewer", E=less, d=-2.1) and "accurate, and" not in one("random", "fewer", E=less, d=-2.2) and "also the less accurate" in one("random", "more", E=more, d=1.5),
            "a small lead of the more accurate one": "also the more accurate" in one("random", "fewer", E=more, d=-1.0) and "accurate, and" not in one("random", "fewer", E=more, d=-1.1) and "accurate, and" not in one("random", "none", E=more),
            "the two changes by their signs": all(x in y for x, y in (("fall by more", two(4, 0)), ("fall by more", two(4, -1)), ("rise by less", two(-1, -3)), ("fall by less", two(0, 3)), ("fall by less", two(-1, 3)), ("rise by more", two(-3, -1)))),
            "the two changes beside MM-5B's, by the same words": [("as on MM-5B" in t, "while on MM-5B they fall by more in ours" in t) for t in (two(x, y, ({"the two changes": "more"}, (), "fall by more")) for x, y in ((4, 0), (-1, -3)))] == [(True, False), (False, True)],
            "a third seed that came apart": all(("the third of our network came apart" in t, "has not run" in t, "This is only described" in t) == (True, False, True) for k in ("random", "against pretrained") for t in [statements(case({k: "fewer"}) | {"third lost": ["our network"]}, (), "reben", ({k: "none"}, (), None))[NAMES[k]]]),
            "arms that cannot be read": all(x.startswith("nothing is said") for x in statements({**case({}), "differences": {}}, (), "reben", ({}, (), None)).values()), "both networks' wrong pixels stand in it": "L3 wrong in 41.0 against 42.0%" in one("random", "more")}
    return {"ok": not bad and all(rest.values()), "ctrl": all(crossed), "sentences": n, "wrong": len(bad), "first wrong": bad[:2], **rest}


def j4() -> dict:
    """Planted patches in 45 scenes: every arm's share follows its error by one law, contradicting = 20 - 0.2 x error; then a random start with 4 points on top."""
    lab = np.random.default_rng(0).integers(200_000, 900_000, 45).astype(float)
    W = np.random.default_rng(1).multinomial(45, np.ones(45) / 45, 1000).astype(float)
    ok = {k: True for k in ("O", "N", "O0", "N0", "O1", "N1", *TESTS)}

    def world(extra=0.0, test=0.0, errors=(42.0, 42.2), n=2):
        g = np.random.default_rng(2)

        def arm(err, more=0.0):
            w3 = lab * np.clip(err / 100 + g.normal(0, 0.03, 45), 0.05, 0.9)
            c = w3 * (20 - 0.2 * err + more + g.normal(0, 0.4, 45)) / 100
            return np.stack([lab, w3 * 1.05, c * 1.4, w3, c], 1)
        z = {f"{k}|score|{s}": arm(e + 0.2 * (s - 42), x) for k, e, x in (("O", 34, 0), ("N", 34, 0), ("O1", 46, 0), ("N1", 46, 0), ("N0", 42, 0), ("Nr", 36, 0)) for s in (SEEDS if k != "N0" else (42, 43, 44)[:n])}
        z |= {"Ol|score|42": arm(38, test), "Nl|score|42": arm(37)} | {f"O0|score|{42 + i}": arm(e, extra + (0 if i < 2 else 1.5)) for i, e in enumerate((*errors, 42.4)[:n])}
        return comparisons(z, "score", W, ok)
    q = {"accuracy alone": world(), "4 points on top": world(4), "4 on top, a network that tests the line lies 5 off it": world(4, 5), "4 on top, one seed 6 beyond the line, one 6 before it": world(4, errors=(52, 28)), "4 on top, three seeds": world(4, n=3)}
    r = {k: [word(c["differences"]["O as it is"]), equal(c, "O"), round(c["line"]["largest"], 1), c["random seeds"]] for k, c in q.items()}
    past = on_line(np.array([50.0]), (np.array([34.0]), np.array([13.2])), (np.array([46.0]), np.array([10.8])))
    outer = [x[0] for x in q["4 on top, three seeds"]["differences"]["random"]["seeds"]], q["4 on top, three seeds"]["differences"]["random"]
    good = r["accuracy alone"][1] == "none" and r["4 points on top"][:2] == ["more", "more"] and r["4 on top, a network that tests the line lies 5 off it"][1] == "none" and r["4 on top, one seed 6 beyond the line, one 6 before it"][1] == "beyond" \
        and r["4 on top, three seeds"][3] == 3 and len(outer[1]["seeds"][0]) == 3 and abs(outer[1]["gap"] - max(max(v) - min(v) for v in outer[1]["seeds"])) < 1e-9 and abs(past[0][0] - 10.8) < 1e-9 and abs(past[1] - 4) < 1e-9
    return {"ok": good, "ctrl": r["accuracy alone"][0] == "fewer", **r}


def j5() -> dict:
    v = {f"{d} {k} {s}": drift(done(d, k, s)["miou"]) for d, ks in (("mm5b", ("N", "O", "O0")), ("reben", ("N", "O"))) for k in ks for s in SEEDS}
    v |= {f"reben {k} {s}": drift(json.loads((Path(str(p).format(s)) / "done.json").read_text())["miou"]) for k, p in LINKED.items() for s in seeds("reben", k)}
    c = {f"mm5b N0 {s}": drift(done("mm5b", "N0", s)["miou"]) for s in SEEDS}
    f = json.loads((BASE / "among_wrong_equal" / "mm5b.json").read_text())["share"]                  # Section 21's control: four arms of one design that differ in accuracy
    four, W3, C3 = ("tokens", "finer", "pixels", "rebuilt"), "L3 wrong, share of labelled", "contradicting where L3 is wrong, %"
    m = lambda x, sv, q: float(np.mean([f[f"{x} {sv} {s}"][q] for s in SEEDS]))
    pairs = [(m(x, sv, W3) - m(y, sv, W3), m(x, sv, C3) - m(y, sv, C3)) for sv in SAVES for x, y in itertools.combinations(four, 2)]
    less, more = (max(abs(q) for w, q in pairs if ((w > 0) == (q < 0)) == t) for t in (True, False))
    every = [100 * f[f"{x} {sv} {s}"][W3] for x in four for sv in SAVES for s in SEEDS]
    borrowed = (round(less, 1), round(more, 1), (round(min(every)), round(max(every)))) == (LESS, MORE, COVERED)
    return {"ok": max(map(abs, v.values())) <= NEAR and borrowed, "ctrl": min(map(abs, c.values())) > NEAR, "largest that passes": max(map(abs, v.values())), "Section 21's control": [less, more, min(every), max(every)], "values": v | c}


GATES = {"J1": j1, "J2": j2, "J3": j3, "J4": j4, "J5": j5}


def cmd_gate(a) -> int:
    f = OUT / "gate.json"
    r = json.loads(f.read_text()) if f.exists() else {}
    r = r["checks"] if r.get("code_sha256") == CODE else {}
    for k in (a.only.split(",") if a.only else GATES):
        q = r[k] = GATES[k]()
        print(k, "pass" if q["ok"] else "FAIL", "| control", "fails as it must" if q["ctrl"] else "DID NOT FAIL", "|", json.dumps({x: y for x, y in q.items() if x not in ("ok", "ctrl")}, default=str)[:900], flush=True)
        TF_put(f, {"code_sha256": CODE, "ok": set(r) == set(GATES) and all(x["ok"] and x["ctrl"] for x in r.values()), "checks": json.loads(json.dumps(r, default=str))})
    ok = json.loads(f.read_text())["ok"]
    print("gate", "PASS" if ok else "not complete or not passed", CODE[:12])
    return 0 if all(r[k]["ok"] and r[k]["ctrl"] for k in (a.only.split(",") if a.only else GATES)) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    p = ap.add_subparsers(dest="cmd", required=True)
    q = p.add_parser("gate"); q.add_argument("--only", default="")
    q = p.add_parser("train"); q.add_argument("--arm", required=True, choices=("N0", "O0", "N1", "O1")); q.add_argument("--seed", type=int, required=True, choices=(*SEEDS, 44))
    q.add_argument("--smoke", choices=("cpu",), default=None); q.add_argument("--die-after", type=int, default=0); q.add_argument("--expect-gpu", required=True)
    p.add_parser("plan")
    q = p.add_parser("predict"); q.add_argument("--who", required=True); q.add_argument("--save", required=True, choices=SAVES); q.add_argument("--expect-gpu", required=True)
    q = p.add_parser("count"); q.add_argument("--data", required=True, choices=tuple(ARMS))
    p.add_parser("read")
    a = ap.parse_args()
    return {"gate": cmd_gate, "train": cmd_train, "plan": cmd_plan, "predict": cmd_predict, "count": cmd_count, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
