#!/usr/bin/env python
"""Paper C: does UPerNet even TerraMind-B and our decoder out? One new arm on MM-5B, in terramind_ft_same.py's loop:

    N      TerraMind-B, every weight trained, three UPerNet decoders on four of its layers, from our tokens     (stored)
    O      our pretrained decoder, the same                                                                     (stored)
    O_lin  ours with one linear layer per level on the last layer's 196 image tokens                            (terramind_ft_linear.py)
    N_lin  TerraMind-B with the same linear layers                                                              (new, here)
N_lin - O_lin compares the two networks a second way, N - N_lin is UPerNet's part for TerraMind-B. The loop, crops, loss, length, saves, maps and
counts are unchanged; the linear layers and the order of the runs are terramind_ft_linear.py's. The rule was written before any run (plan, Section 25).

    gate                                    CPU  T1-T7, each with a control that must fail
    cost    --expect-gpu CARD               20 steps on training crops, then half against full precision; nothing saved or scored
    arm                                     CPU  the next run, or the choice
    train   --lr X --seed S --expect-gpu CARD            (--smoke gpu|cpu)
    predict --run R --save score|loss --expect-gpu CARD  the test crops, for the chosen runs of the finished arm; needs linear_tm/GO_TEST
    count                                   CPU
    ours                                    CPU  whether O_lin's counts are there, which the read needs
    read                                    CPU  (count and read take --stand-in: a rehearsal on stored runs, in a folder of its own)
T1 the network under the linear layers is N's: first weights and features, bit for bit (control: a random start)
T2 a cell's answer depends on the last layer's state of its own token alone, and cells lie as in N (controls: UPerNet; the cells turned over)
T3 every weight that is used trains (control: with TerraMind-B frozen only the linear layers move)
T4 the order of the runs with N's scores and O_lin's, every branch (controls: another margin; O_lin's scores left out)
T5 every sentence comes out of planted numbers and is true of thousands of random intervals (control: another case's)
T6 a run stopped after an epoch and resumed ends at the same weights (control: the other seed)
T7 test maps only for the chosen runs of the finished arm (control: the answers change once the last run is there)
"""
import argparse
import hashlib
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path

_B = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
os.environ.setdefault("TMFT_SAME_OUT", str(_B / "linear_tm"))
LIN = Path(os.environ.get("TMFT_LINEAR", str(_B / "linear")))                         # O_lin's folder: only read here
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np                                                                    # noqa: E402
import terramind_ft_linear as L                                                       # noqa: E402

S = L.S
CODE = hashlib.sha256(Path(__file__).read_bytes() + L.CODE.encode()).hexdigest()
RATE, WIDE, SAVES, SEARCH = 2e-5, 768, L.SAVES, L.SEARCH                              # N's chosen rate; TerraMind-B's values a token
UPER = tuple(S.STORED.format(s) for s in (42, 43, 44))
NAME, REFERENCE = "terramind_linear_lr{:g}_s{}", "reference.json"
_OWN = {}


# ------------------------------------------------------------------------------------------------------- the network
def linear():
    """terramind_ft_linear.py's layer, for TerraMind-B's 768 values a token."""
    import torch.nn.functional as F
    from torch import nn

    class Linear(nn.Module):
        def __init__(self, n: int):
            super().__init__()
            from terratorch.models.heads import SegmentationHead
            self.head = SegmentationHead(WIDE, n, dropout=0.1)

        def cells(self, feats):
            x = feats[-1]                                                             # the last layer after the final norm, 196 tokens
            return self.head(x.transpose(1, 2).reshape(len(x), WIDE, 14, 14))

        def forward(self, feats, size):
            return F.interpolate(self.cells(feats), size=size, mode="bilinear")
    return Linear


def theirs(start: str = "pretrained"):
    """N's own network and decoders in the loop, whatever was swapped in before. Returns terramind_ft."""
    import terramind_ft as TF
    TF.build = _OWN.setdefault("build", TF.build)
    return L.swap_all("terramind", start)


def swap(*_):
    """N's encoder in the loop, with a linear layer per level in place of its decoders. Returns terramind_ft."""
    import torch
    import terramind_ft_cost as C
    TF = theirs()
    every, Linear = TF.build, linear()

    def build(source, decoder, levels=(1, 2, 3), seed=42, pretrained=True):
        m = every(source, "upernet", levels, seed, pretrained)
        torch.manual_seed(seed)
        m.levels = torch.nn.ModuleDict({f"L{k}": Linear(C.CLASSES["mm5b"][k - 1]) for k in levels})
        return m
    TF.build = build
    TF.run_name = lambda a: NAME.format(a.lr, a.seed) + ("_smoke" if a.smoke else "")
    return TF


# ---------------------------------------------------------------------------------------------------------- the runs
def gated() -> None:
    g = json.loads((S.OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the checks have not passed on this version")


def upernet() -> tuple:
    """N's selection scores, the means of its three seeds: over the levels, and L3's."""
    return tuple(np.mean([L.selection(json.loads((S.BASE / "runs" / n / "done.json").read_text())) for n in UPER], 0).tolist())


def rule(done: dict, n: tuple, ours, search: bool, margin: float = S.MARGIN) -> dict:
    """terramind_ft_linear.py's, at N's rate and against N (n); and the rate is also searched if the arm reads far below our own linear layers (ours,
    None if they had not finished), so that no lead of ours is a poor rate of TerraMind-B's. Far below either one is far below the higher of the two."""
    keep, L.RATE = L.RATE, RATE
    try:
        r = L.rule(done, tuple(map(max, n, ours)) if ours else n, search, margin)
    finally:
        L.RATE = keep
    if r.pop("below_O_on_selection", None):
        two = [(done[RATE, 42][k] + done[RATE, 43][k]) / 2 for k in (0, 1)]
        for name, x in (("below_N_on_selection", n), ("below_O_lin_on_selection", ours)):
            r[name] = dict(zip(("mean over the levels", "L3"), (x[k] - two[k] for k in (0, 1)))) if x else None
    return r


def our_linear() -> dict:
    """O_lin's chosen runs and the means of their selection scores, or None. As written down by the first `arm` after this arm's second seed: nothing
    that happens to O_lin later changes this arm's choice."""
    f = S.OUT / REFERENCE
    if f.exists():
        return json.loads(f.read_text())
    with our_linear_arm():
        try:
            runs = L.chosen()
        except SystemExit:
            return {"runs": [], "selection": None}
    return {"runs": runs, "selection": np.mean([L.selection(json.loads((LIN / "runs" / n / "done.json").read_text())) for n in runs], 0).tolist()}


def state() -> dict:
    return rule(S.finished("terramind", "linear"), upernet(), our_linear()["selection"], (S.OUT / SEARCH).exists())


def chosen() -> list:
    r = state()
    if "choice" not in r:
        raise SystemExit("the arm is not finished")
    return [NAME.format(r["choice"], s) for s in r["seeds"]]


@contextmanager
def our_linear_arm():
    """terramind_ft_linear.py's functions on their own folder."""
    keep, S.OUT = S.OUT, LIN
    try:
        yield
    finally:
        S.OUT = keep


def cmd_arm(a) -> int:
    import terramind_ft as TF
    if not (S.OUT / REFERENCE).exists() and all((RATE, s) in S.finished("terramind", "linear") for s in (42, 43)):
        TF.put(S.OUT / REFERENCE, our_linear() | {"when": TF.now()})
    r = state()
    print(f"--lr {r['run'][0]:g} --seed {r['run'][1]}" if "run" in r else "CHOICE " + json.dumps(r | {"runs": chosen()}) if "choice" in r else "SEARCH NEEDED " + json.dumps(r))
    return 0


def cmd_train(a) -> int:
    if not a.smoke:
        gated()
        r = state()
        if (a.lr, a.seed) != tuple(r.get("run", ())) and not (S.OUT / "runs" / NAME.format(a.lr, a.seed)).exists():
            raise SystemExit(f"not the rule's next run: {r}")
    TF = swap()
    return TF.cmd_train(argparse.Namespace(cmd="train", way="frozen" if a.frozen else "all", decoder="linear", lr=a.lr, schedule="fixed", seed=a.seed, input="tokens", levels=[1, 2, 3],
                                           smoke=a.smoke, repeat=False, die_after=a.die_after, expect_gpu=a.expect_gpu, net="terramind", start="linear", added_by=CODE))


def cmd_cost(a) -> int:
    S.swap = swap
    rc = S.cmd_cost(argparse.Namespace(net="terramind", start="pretrained", expect_gpu=a.expect_gpu))
    f = S.OUT / f"cost_terramind_{a.expect_gpu.replace(' ', '')}.json"
    r = json.loads(f.read_text())
    f.write_text(json.dumps(r | {"loop_code_sha256": r["code_sha256"], "code_sha256": CODE}, indent=1))
    return rc


def cmd_predict(a) -> int:
    gated()
    if a.run not in chosen():
        raise SystemExit("test maps are written for the chosen runs of the finished arm only")
    swap()
    import terramind_ft_read as RD
    return RD.cmd_predict(argparse.Namespace(run=a.run, split="test", save=a.save, draws=False, limit=0, expect_gpu=a.expect_gpu))


def cmd_count(a) -> int:
    """This arm's counts by the frozen reader, and Section 21's where L3 is wrong."""
    import terramind_ft_among_wrong as AW
    runs = chosen()
    for n in runs:
        for save in SAVES:
            S.cmd_count(argparse.Namespace(who=f"{n}@{save}"))
    AW.BASE = S.BASE
    return AW.cmd_count(argparse.Namespace(o=runs[:2], folder=S.OUT, out=S.OUT / "among_wrong"))


def cmd_ours(a) -> int:
    with our_linear_arm():
        try:
            runs = L.chosen()
        except SystemExit:
            runs = []
    need = [LIN / "among_wrong" / "among_wrong.npz"] + [LIN / "counts" / f"{n}@{sv}__{w}.npz" for n in runs for sv in SAVES for w in ("alone", "tree", "path", "wrong")]
    print("READY " + " ".join(runs) if runs and all(f.exists() for f in need) else "WAITS: our own linear layers have no counts")
    return 0


# --------------------------------------------------------------------------------------------------------- the words
_N = "With one linear layer per level on the last layer, from the same tokens and under one recipe, "
NETS = {"higher": _N + "TerraMind-B scores higher than our decoder at L3", "lower": _N + "our decoder scores higher than TerraMind-B at L3",
        "within the bar": _N + "the two networks score within 3 points of each other at L3",
        "not found": _N + "we did not find a difference between the two networks at L3, and one of 3 points or more is not ruled out"}
UPERNET = {"higher": "Under this recipe, TerraMind-B scores higher at L3 with UPerNet decoders on four of its layers than with one linear layer per level on the last",
           "lower": "Under this recipe, TerraMind-B scores higher at L3 with one linear layer per level on its last layer than with UPerNet decoders on four",
           "within the bar": "Under this recipe, UPerNet decoders on four layers change TerraMind-B's L3 score by less than 3 points against one linear layer per level on the last",
           "not found": "Under this recipe, we did not find a difference at L3 for TerraMind-B between UPerNet decoders on four layers and one linear layer per level on the last, and one of 3 points or more is not ruled out"}
UPER_NETS = {k: "With UPerNet decoders, " + v[0].lower() + v[1:] for k, v in S.NETS.items()}         # the stored sentence, named so that the two can stand together
DEPENDS = {True: "How the two compare depends on what reads the classes, UPerNet decoders or linear layers: {}",
           False: "That how the two compare depends on what reads the classes, UPerNet decoders or linear layers, is not shown: {}"}
SKIPPED = "TerraMind-B's rate was not held against our linear layers, which had not finished when it was chosen"
# model/base_model/modeling_llama.py: norm, then lm_head. terratorch's terramind.py: encoder_norm, decoder_proj_context, 12 decoder blocks
READER = "our last layer was pretrained under a linear layer, TerraMind-B's was not; whether the lead comes from that is not tested"
RATED = {(False, False): "the rates of the two arms with linear layers were not searched", (True, False): "the rate of our arm with linear layers was not searched",
         (False, True): "the rate of TerraMind-B's arm with linear layers was not searched", (True, True): ""}           # (TerraMind-B's searched, ours searched)
PAIRS = {"with linear layers, TerraMind-B minus ours": ("nlin", "olin"), "TerraMind-B, UPerNet minus linear layers": ("n", "nlin"),
         "with UPerNet, TerraMind-B minus ours (stored)": ("n", "o"), "ours, UPerNet minus linear layers (Section 23)": ("o", "olin")}
_H = "With linear layers, TerraMind-B's three levels contradict each other "
HEADS = {"fewer": _H + "less than our network's", "more": _H + "more than our network's",
         "no difference found": "With linear layers, we found no difference between the two networks in how often their three levels contradict each other",
         L.OFF: f"With linear layers, TerraMind-B's three levels against our network's, contradictions: {L.OFF}"}


def rated(searched: tuple, held: bool, ours_leads: bool = False) -> str:
    """The note on the two rates. held: TerraMind-B's was held against our linear layers on the selection crops. ours_leads: and on what each last layer
    was pretrained under."""
    return L.aside(RATED[searched], "" if searched[0] or held else SKIPPED, READER if ours_leads else "")


def one_save(m: dict, RD, searched: tuple, held: bool = True) -> dict:
    """m: arm -> terramind_ft_read.mean's. searched: whether TerraMind-B's and our own rate with linear layers were."""
    D = {n: {k: RD.compare(m[x], m[y], k) for k in S.KEYS} for n, (x, y) in PAIRS.items()}
    a, b, c, _ = PAIRS
    gap = lambda x: {"point": m[x[0]]["miou3"]["point"] - m[x[1]]["miou3"]["point"], "reps": m[x[0]]["miou3"]["reps"] - m[x[1]]["miou3"]["reps"], "gap": max(RD.seed_gap(m[q]["miou3"]["seeds"]) for q in x)}
    turn = S.twice(gap(PAIRS[a]), gap(PAIRS[c]))
    two, one = rated(searched, held), rated((searched[0], True), True)
    w = {"the two networks with linear layers": S.say(NETS, D[a]["miou3"]) + rated(searched, held, S.size(D[a]["miou3"]) == "lower"), "the two networks with UPerNet decoders (stored)": S.say(UPER_NETS, D[c]["miou3"])}
    if S.size(D[a]["miou3"]) in ("higher", "lower"):
        w["does what reads the classes change how the two compare"] = DEPENDS[not turn["ci"][0] <= 0 <= turn["ci"][1] and turn["over_gaps"]].format(L.points(turn)) + two
    w |= {"UPerNet or a linear layer, TerraMind-B": S.say(UPERNET, D[b]["miou3"]) + one, "levels fit the tree with linear layers, TerraMind-B against ours": S.fits_tree(D[a]["agree"], RD) + two,
          "levels fit the tree, TerraMind-B with UPerNet against its linear layers": S.fits_tree(D[b]["agree"], RD) + one}
    return {"differences": D, "how the two compare, linear layers minus UPerNet": turn, "words": w}


def contradictions(W, sv: str, runs: dict, searched: tuple, held: bool = True) -> dict:
    """Of the pixels where L3 is wrong, the share whose levels contradict the tree: TerraMind-B's linear layers against ours."""
    import terramind_ft_among_wrong as AW
    z = {k: dict(np.load(f / "among_wrong" / "among_wrong.npz")) for k, f in (("nlin", S.OUT), ("olin", LIN))}
    for k, q in z.items():
        if str(q["code"]) != AW.CODE or q["o"].tolist() != runs[k][:2]:
            raise SystemExit("the read is invalid: contradictions counted by another version or for other runs")
    share = lambda k: AW.averaged(lambda s: [(z[k][f"O|{sv}|{s}"][:, 3], z[k][f"O|{sv}|{s}"][:, 2])], W)
    wrong = tuple(float(np.mean([z[k][f"O|{sv}|{s}"][:, 0].sum() for s in AW.SEEDS])) for k in ("nlin", "olin"))
    c = AW.RD.compare(share("nlin"), share("olin"), "x")
    return {"words": HEADS[AW.word(c)] + AW.noted(c, wrong) + rated(searched, held), "difference": c, "size": AW.size(c)}


def two_saves(best: str, low: str) -> str:
    """A sentence that may stand at one of the saves only."""
    if best and low:
        return S.both(best, low)
    no = "no network leads by the bar"
    return f"{best} (best-scoring save; at the lowest-loss save {no})" if best else f"{low} (lowest-loss save; at the best-scoring save {no})" if low else ""


def cmd_read(a) -> int:
    gated()
    import terramind_ft as TF
    import terramind_ft_read as RD
    q, runs = state(), {"nlin": chosen(), "n": list(UPER), "o": list(L.UPER)}
    with our_linear_arm():
        qo, runs["olin"] = L.state(), L.chosen()
    at = {"nlin": S.OUT, "olin": LIN, "n": S.BASE, "o": L.FIRST}
    done = {(k, n): json.loads((at[k] / "runs" / n / "done.json").read_text()) for k, v in runs.items() for n in v}
    ref = {s: done["n", S.STORED.format(s)] for s in (42, 43, 44)}
    bad = [n for (k, n), d in done.items() if d["views"] != ref[d["cfg"]["seed"]]["views"] or d["code_sha256"] != ref[42]["code_sha256"] or "TITAN V" not in d["gpu"]]
    bad += [n for k, c in (("nlin", CODE), ("olin", L.CODE)) for n in runs[k] if (done[k, n]["cfg"]["decoder"], done[k, n]["cfg"].get("added_by")) != ("linear", c) and not a.stand_in]
    if bad or ref[42]["views"] == ref[43]["views"]:
        raise SystemExit(f"the read is invalid: other crops, another loop, another card or other decoders: {bad}")
    W, searched, held = RD.R.boot_weights(RD.SCENES), (q["searched"], qo["searched"]), q["below_O_lin_on_selection"] is not None

    def stats(who: str, f: Path, way: str = "alone") -> dict:
        RD.COUNTS = f / "counts"
        return RD.stats(RD.load(who, way), W)
    out, con = {}, {}
    for sv in SAVES:
        st = {k: [stats(f"{n}@{sv}", at[k]) for n in v] for k, v in runs.items()}
        wrong = {f"{k} {n}": stats(f"{n}@{sv}", at[k], "wrong")["miou3"][0] / max(x["miou3"][0], 1e-9) for k, v in runs.items() for n, x in zip(v, st[k])}
        if max(wrong.values()) >= 0.5:
            raise SystemExit(f"the read is invalid: another crop's tokens read too well: {wrong}")
        m = {k: RD.mean(v) for k, v in st.items()}
        out[sv] = one_save(m, RD, searched, held) | {"seeds": {k: {x: v[x]["seeds"] for x in S.KEYS} for k, v in m.items()}, "another_crop_share": wrong}
        out[sv]["free"] = {w: {k: {x: y["seeds"] for x, y in RD.mean([stats(f"{n}@{sv}", at[k], w) for n in v]).items() if x in S.KEYS} for k, v in runs.items()} for w in ("tree", "path")}
        con[sv] = contradictions(W, sv, runs, searched, held)
    keys = list(dict.fromkeys(k for s in SAVES for k in out[s]["words"]))
    words = {k: two_saves(*(out[s]["words"].get(k, "") for s in SAVES)) for k in keys}
    words["contradictions where L3 is wrong, TerraMind-B's linear layers against ours"] = S.both(con["score"]["words"], con["loss"]["words"])
    if max(len(runs[k]) for k in ("nlin", "olin")) > 2:
        words["seeds"] = "Contradictions use two seeds (42 and 43), the scores every seed that was trained"
    TF.put(S.OUT / "read.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "runs": runs, "words": words, "rate": {"TerraMind-B": q, "ours": qo, "reference": our_linear()}, "saves": out, "contradictions": con, "stand_in": a.stand_in})
    name = lambda s: "Best-scoring" if s == "score" else "Lowest-loss"
    md = [f"# The two networks with one linear layer per level ({TF.now()}; MM-5B's 3,389 test crops, a further look at them)", ""] + [f"- **{k}:** {x}" for k, x in words.items()]
    md += S.beside(out, tuple(PAIRS)) + ["- *L3, TerraMind-B minus ours, with linear layers minus with UPerNet:* " + "; ".join(f"{name(s).lower()} save: {L.points(x)}, largest seed gap {x['largest_seed_gap']:.1f}" for s in SAVES for x in [out[s]["how the two compare, linear layers minus UPerNet"]])]
    md += [f"- *contradictions where L3 is wrong, TerraMind-B's linear layers against ours, {name(s).lower()} save:* {con[s]['size']}" for s in SAVES]
    below = lambda x: " and ".join(f"{v:.1f} points ({n})" for n, v in x.items())
    rate = {"TerraMind-B": (q, below(q["below_N_on_selection"]) + (f", and below our linear layers by {below(q['below_O_lin_on_selection'])}" if held else f"; {SKIPPED}")), "ours": (qo, below(qo["below_O_on_selection"]))}
    md += [f"- *rate, {k}:* {r['choice']:g}, seeds {r['seeds']}, tried {sorted(r['tried'])}, " + ("searched" if r["searched"] else "not searched") + f"; on the selection crops the first two seeds read below UPerNet by {x}" for k, (r, x) in rate.items()]
    md += ["- *what this is:* a second way to compare the two networks, not a cleaner one. A linear layer reads one layer only, and the two last layers were pretrained under different readers: ours under one linear layer that names the next token, TerraMind-B's under a decoder of 12 layers. Neither was pretrained to name classes. A lead of ours with linear layers could come from that"]
    title = {"n": "N, TerraMind-B, three UPerNet decoders", "nlin": "N_lin, TerraMind-B, three linear layers", "o": "O, ours, three UPerNet decoders", "olin": "O_lin, ours, three linear layers"}
    row = lambda s: " | ".join(" / ".join(f"{z:.{3 if k == 'agree' else 1}f}" for z in s[k]) for k in S.KEYS)
    for sv, r in out.items():
        md += ["", f"## {name(sv)} save, seed by seed", "", "| | L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % |", "|---" * 7 + "|"] + [f"| {title[k]} | {row(r['seeds'][k])} |" for k in title]
        md += [f"| {title[k]}, {'parents from the tree' if w == 'tree' else 'best path'} | {row(x[k])} |" for w, x in r["free"].items() for k in title]
        for n, x in r["differences"].items():
            md += ["", f"**{n}**: " + "; ".join(f"{k} {c['difference']:+.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}], seed gap {c['largest_seed_gap']:.3f}" for k, c in x.items())]
    (S.OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# --------------------------------------------------------------------------------------------------------- the gate
def t1() -> dict:
    import torch
    n = theirs().build("tokens", "upernet", (1, 2, 3), 42).eval()
    r = theirs("random").build("tokens", "upernet", (1, 2, 3), 42).eval()
    TF = swap()
    m = TF.build("tokens", "linear").eval()
    x = torch.randint(0, 15360, (2, 14, 14), generator=torch.Generator().manual_seed(0))
    a, b, c = (q.encoder.state_dict() for q in (m, n, r))
    with torch.no_grad():
        f, g, h = (TF.forward(q, x, "tokens") for q in (m, n, r))
    same = lambda p, q: len(p) == len(q) == 12 and all(torch.equal(s, t) for s, t in zip(p, q))
    k, new = max(b, key=lambda s: b[s].numel()), sum(p.numel() for p in m.levels.parameters())
    return {"ok": set(a) == set(b) and all(torch.equal(a[s], b[s]) for s in a) and same(f, g) and tuple(f[-1].shape) == (2, 196, WIDE) and new == 769 * 34 and len(m.levels.state_dict()) == 6,
            "ctrl": not same(f, h) and not torch.equal(a[k], c[k]), "weights in the linear layers": new, "in N's decoders": sum(p.numel() for p in n.levels.parameters()), "tensors": len(a)}


def t2() -> dict:
    import torch
    n = theirs().build("tokens", "upernet").eval()
    TF = swap()
    m = TF.build("tokens", "linear").eval()
    x, (r, c) = torch.randint(0, 15360, (1, 14, 14), generator=torch.Generator().manual_seed(0)), (5, 9)
    ok, ctrl = [], []
    with torch.no_grad():
        f = TF.forward(m, x, "tokens")
        others = [q + (i != 11) * torch.randn_like(q) for i, q in enumerate(f)]
        one = [q.clone() for q in f]
        one[11][:, r * 14 + c] += 5.0
        for k in m.levels:
            p, u = m.levels[k], n.levels[k]
            d = (p.cells(one) - p.cells(f)).abs().amax((0, 1)) > 0
            ok += [torch.equal(p(others, (224, 224)), p(f, (224, 224))), bool(d[r, c]) and int(d.sum()) == 1]
            v = (u(one, (224, 224)) - u(f, (224, 224))).abs().amax((0, 1))
            v[16 * r:16 * r + 16, 16 * c:16 * c + 16] = 0
            ctrl += [not torch.equal(u(others, (224, 224)), u(f, (224, 224))), float(v.max()) > 0]
            grid = u.reshape(u.select(f))[-1]                                          # terratorch's own way from tokens to cells, as N uses it
            ok.append(torch.equal(p.head(grid), p.cells(f)))
            ctrl.append(not torch.equal(p.head(grid.transpose(2, 3)), p.cells(f)))
    return {"ok": all(ok) and len(ok) == 9, "ctrl": all(ctrl) and len(ctrl) == 9}


def t4() -> dict:
    at = upernet()

    def play(f, search, ours=None, **kw):
        done, order = {}, []
        for _ in range(14):
            r = rule(done, at, ours, search, **kw)
            if "run" not in r:
                return r, order
            order.append(r["run"])
            done[r["run"]] = f(*r["run"])
        raise RuntimeError("no end")
    hill = lambda top, m, l3, s43=0.0: lambda lr, s: (at[0] + m - 4 * abs(math.log(lr / top) / math.log(5)), at[1] + l3 + (s43 if s == 43 else 0))
    near, on = play(hill(2e-5, -1.5, -1), True)
    apart, oa = play(hill(2e-5, -1.5, -2, 3.5), True)
    low, ol = play(hill(2e-5, -9, -1), False)
    third, ot = play(hill(2e-5, -1.5, -3.4), False)
    found, of = play(hill(1e-4, -4, -1), True)
    end, oe = play(hill(4e-6, -4, -1), True)
    just, _ = play(hill(2e-5, -2.6, -2.9), False)
    other, _ = play(hill(2e-5, -1.5, -1), True, margin=1.0)
    two, up = [(2e-5, 42), (2e-5, 43)], lambda m, l3: (at[0] + m, at[1] + l3)
    # near N, and against our own linear layers: near them, far below at L3 alone, far below in the mean alone, far above, and a search that finds a better rate
    beside, ob = play(hill(2e-5, -1.5, -1), True, up(1.1, 1.2))
    third_, o3 = play(hill(2e-5, -1.5, -2.9), False, up(1.1, 1.2))
    mean_, om = play(hill(2e-5, -1.5, 0), False, up(1.2, 1.2))
    above, oo = play(hill(2e-5, -1, -1), True, up(-9, -9))
    better, ot_ = play(hill(1e-4, 2, 0), True, up(6, 1))
    alone, _ = play(hill(2e-5, -1.5, -2.9), True)
    z, same = np.random.default_rng(0), True
    for _ in range(4000):
        o = None if z.random() < 0.2 else tuple(z.normal(at, 3).tolist())
        a, b = z.normal(at, 3), z.normal(at, 3)
        r = rule({(RATE, 42): tuple(a), (RATE, 43): tuple(b), (RATE, 44): tuple(a)}, at, o, False)
        far = any(x[0] - (a[0] + b[0]) / 2 > S.MARGIN or x[1] - (a[1] + b[1]) / 2 > 3 for x in (at, o) if x)
        same &= ("search_needed" in r) == far and (r["below_O_lin_on_selection"] is None) == (o is None) and abs(r["below_N_on_selection"]["L3"] - (at[1] - (a[1] + b[1]) / 2)) < 1e-9
    ok = {"near": (near["choice"], near["seeds"], near["searched"], on) == (RATE, [42, 43], False, two), "a third seed": (apart["seeds"], oa[-1]) == ([42, 43, 44], (2e-5, 44)),
          "needed, not allowed": all(r.get("search_needed") and "choice" not in r and q == two for r, q in ((low, ol), (third, ot))), "found": (found["choice"], found["searched"]) == (1e-4, True) and (1e-4, 43) in of,
          "an end": end["choice"] == 4e-6 and end["at_an_end"] and (4e-6, 42) in oe, "just near": just["choice"] == RATE and not just["searched"], "our own arm's rate is untouched": L.RATE == 1e-4,
          "near ours too": (beside["choice"], beside["searched"], ob) == (RATE, False, two), "far below ours": all(r.get("search_needed") and q == two for r, q in ((third_, o3), (mean_, om))),
          "far above ours": (above["choice"], above["searched"], oo) == (RATE, False, two), "far below ours, searched": (better["choice"], better["searched"]) == (1e-4, True) and (1e-4, 43) in ot_,
          "4,000 random arms against the rule by hand": same}
    return {"ok": all(ok.values()), "ctrl": other["searched"] and not alone["searched"], "failed": [k for k, v in ok.items() if not v], "runs": [len(q) for q in (on, oa, ol, of, oe, ob, ot_)], "N on the selection crops": at}


def t5() -> dict:
    import terramind_ft_read as RD
    n, z = 1000, np.random.default_rng(0)
    e = {k: z.normal(0, 0.5, n) for k in ("n", "o", "nlin", "olin")}

    def arm(k, l3, gap=0.4, agree=0.94, wide=1.0):
        q = lambda v, w: {"point": float(np.mean(v)), "reps": np.mean(v) + w * e[k], "seeds": [float(x) for x in v]}
        return {x: q([l3 - gap / 2, l3 + gap / 2], wide) for x in S.KEYS if x != "agree"} | {"agree": q([agree, agree], 0.002)}

    def play(nlin, olin, nn=34.3, oo=33.5, searched=(False, False), agree=0.94, held=True, **kw):
        m = {"n": arm("n", nn), "o": arm("o", oo), "nlin": arm("nlin", nlin, agree=agree, **kw), "olin": arm("olin", olin, **kw)}
        return one_save(m, RD, searched, held)["words"]
    a, b, d, u, f, g = ("the two networks with linear layers", "the two networks with UPerNet decoders (stored)", "does what reads the classes change how the two compare", "UPerNet or a linear layer, TerraMind-B",
                        "levels fit the tree with linear layers, TerraMind-B against ours", "levels fit the tree, TerraMind-B with UPerNet against its linear layers")
    note = {k: f" ({v})" if v else "" for k, v in RATED.items()}
    got = {"level": play(33.8, 33.3), "TerraMind-B leads": play(33.0, 27.0), "ours leads": play(26.0, 32.0), "leads, but the decoder is not shown to matter": play(33.0, 29.6, nn=36.0, oo=33.5), "wide": play(32.0, 31.0, wide=5.0),
           "within a seed gap": play(33.0, 28.0, gap=6.0), "under 3 points": play(33.0, 30.8), "searched": play(33.0, 27.0, searched=(True, True)), "one searched": play(33.0, 27.0, searched=(True, False)), "less consistent": play(32.0, 31.5, agree=0.90),
           "not held": play(26.0, 32.0, held=False), "not held, but searched": play(26.0, 32.0, searched=(True, False), held=False),
           "ours ahead under 3 points": play(30.8, 33.0), "ours ahead within a seed gap": play(28.0, 33.0, gap=6.0), "ours leads, both searched": play(26.0, 32.0, searched=(True, True))}
    want = {"level": ("within the bar", None, "within the bar"), "TerraMind-B leads": ("higher", True, "within the bar"), "ours leads": ("lower", True, "higher"), "leads, but the decoder is not shown to matter": ("higher", False, None),
            "wide": ("not found", None, "not found"), "searched": ("higher", True, "within the bar"), "one searched": ("higher", True, "within the bar")}
    ok = {}
    for k, (x, turn, up) in want.items():
        s = {"searched": (True, True), "one searched": (True, False)}.get(k, (False, False))
        ok[k] = got[k][a] == NETS[x] + (f" ({RATED[s]}; {READER})" if x == "lower" else note[s]) and got[k][b] == UPER_NETS["within the bar" if k != "leads, but the decoder is not shown to matter" else "higher"] + (", but under 3 points: not a finding" if k == "leads, but the decoder is not shown to matter" else "") \
            and (d in got[k]) == (turn is not None) and (turn is None or got[k][d].startswith(DEPENDS[turn].split("{")[0]) and got[k][d].endswith(note[s])) and (up is None or got[k][u] == UPERNET[up] + note[s[0], True])
    ok["short of the bar"] = got["within a seed gap"][a] == NETS["higher"] + ", but within a seed gap: not a finding" + note[False, False] and got["under 3 points"][a] == NETS["higher"] + ", but under 3 points: not a finding" + note[False, False] \
        and d not in got["within a seed gap"] and d not in got["under 3 points"]
    ok["the turn's points"] = got["TerraMind-B leads"][d].startswith(DEPENDS[True].format("+5.2 points [")) and got["ours leads"][d].startswith(DEPENDS[True].format("-6.8 points ["))
    ok["the rate that was not held"] = all(got["not held"][k].endswith(f" ({RATED[False, False]}; {SKIPPED}{t_})") for k, t_ in ((a, f"; {READER}"), (d, ""), (f, ""))) and got["not held"][u].endswith(f" ({RATED[False, True]})") \
        and not any(SKIPPED in x for k, g in got.items() for x in g.values() if k != "not held")
    lead = ("ours leads", "not held", "not held, but searched", "ours leads, both searched")
    ok["what each last layer was pretrained under, where ours leads and nowhere else"] = all((READER in x) == (k in lead and q == a) for k, g_ in got.items() for q, x in g_.items()) \
        and got["ours leads, both searched"][a] == f"{NETS['lower']} ({READER})" and all(got[k][a].startswith(NETS["lower"] + ", but ") for k in ("ours ahead under 3 points", "ours ahead within a seed gap"))
    ok["the stored sentence is named"] = all(v.startswith("With UPerNet decoders, from the same tokens and under one recipe, ") for v in UPER_NETS.values()) and all(v.startswith("With one linear layer per level") for v in NETS.values())
    ok["agreement"] = got["level"][f] == "as consistent" + note[False, False] and got["less consistent"][f] == "less consistent" + note[False, False] and got["less consistent"][g] == "more consistent" + note[False, True]
    ok["at two saves"] = (two_saves("", ""), two_saves("a", "a")) == ("", "a") and two_saves("a", "").endswith("(best-scoring save; at the lowest-loss save no network leads by the bar)") and two_saves("", "b").startswith("b (lowest-loss save") \
        and two_saves("a", "b") == "a (best-scoring save). At the lowest-loss save: b"
    texts = [*NETS.values(), *UPERNET.values(), *DEPENDS.values(), *HEADS.values(), *[v for v in RATED.values() if v], *UPER_NETS.values()]
    ok["all sentences differ"] = len(set(texts)) == len(texts) == 4 + 4 + 2 + 4 + 3 + 4
    ok["no sentence claims more than its reading"] = all((" less" in t) == (w == "fewer") and (" more" in t) == (w == "more") for w, t in HEADS.items())

    def true(d_, lo, hi, gap, T):
        """A sentence's own conditions, asked of the numbers it was given."""
        t = S.say(T, {"difference": d_, "ci": [lo, hi], "largest_seed_gap": gap, "over_gaps": abs(d_) > gap})
        far = max(abs(lo), abs(hi)) >= 3 or gap >= 3
        if t in (T["not found"], T["within the bar"]):
            return lo <= 0 <= hi and far == (t == T["not found"])
        return not lo <= 0 <= hi and t.startswith(T["higher" if d_ > 0 else "lower"]) and ("not a finding" in t) == (abs(d_) < 3 or abs(d_) <= gap)
    y = np.random.default_rng(1)
    draw = [(q, q - x, q + w, h) for q, x, w, h in zip(y.normal(0, 4, 4000), y.exponential(2.5, 4000), y.exponential(2.5, 4000), y.exponential(1.5, 4000))]
    ok["4,000 random intervals, every sentence true"] = all(true(*q, T) for q in draw for T in (NETS, UPERNET))
    # whole planted sets: the sentence on the decoder stands exactly when a network leads by the bar, and says what its own interval says
    fine, seen = True, set()
    for _ in range(1500):
        v = {k: arm(k, y.uniform(24, 38), abs(y.normal(0, 1.5)), y.uniform(0.85, 0.97), y.uniform(0.2, 3)) for k in e}
        r = one_save(v, RD, (True, True))
        c, t, w = r["differences"][next(iter(PAIRS))]["miou3"], r["how the two compare, linear layers minus UPerNet"], r["words"]
        point = (v["nlin"]["miou3"]["point"] - v["olin"]["miou3"]["point"]) - (v["n"]["miou3"]["point"] - v["o"]["miou3"]["point"])
        leads = abs(c["difference"]) >= 3 and not c["ci"][0] <= 0 <= c["ci"][1] and abs(c["difference"]) > c["largest_seed_gap"]
        shown = not t["ci"][0] <= 0 <= t["ci"][1] and abs(t["difference"]) > t["largest_seed_gap"]
        fine &= (d in w) == leads and abs(t["difference"] - point) < 1e-9 and (not leads or w[d].startswith("How") == shown) and [k for k, x in w.items() if READER in x] == ([a] if leads and c["difference"] < 0 else [])
        seen.add((leads, shown))
    ok["1,500 planted sets, the sentence on the decoder"] = fine and len(seen) == 4
    return {"ok": all(ok.values()), "ctrl": got["TerraMind-B leads"][a] != got["ours leads"][a] and got["level"][a] != got["wide"][a], "failed": [k for k, v in ok.items() if not v], "got": got["TerraMind-B leads"]}


def tiny(tag: str, *args, resume: bool = False) -> dict:
    """Two epochs of two steps on the CPU, in this gate's own scratch folder. With the weights that moved."""
    import shutil
    import subprocess
    import torch
    d = S.OUT / "gate_smoke" / tag
    if d.exists():
        shutil.rmtree(d)
    env = {k: v for k, v in os.environ.items() if k != "TMFT_OUT"} | {"TMFT_SAME_OUT": str(d), "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""}
    go = lambda *x: subprocess.run([sys.executable, __file__, "train", *args, "--smoke", "cpu", "--expect-gpu", "none", *x], env=env, capture_output=True, text=True)
    if resume:
        z = go("--die-after", "1")
        assert z.returncode == 9, z.stderr[-3000:]
    z = go()
    if z.returncode or (resume and "resumed after epoch 1" not in z.stdout):
        raise SystemExit(f"{tag}: rc {z.returncode}\n{z.stdout[-1000:]}\n{z.stderr[-3000:]}")
    p = next((d / "runs").glob("*/done.json"))
    r = json.loads(p.read_text())
    if tag in ("whole", "frozen"):
        m0 = swap().build("tokens", "linear", (1, 2, 3), 42)
        m1 = torch.load(p.parent / "last.pt", map_location="cpu", weights_only=False)["model"]
        old, grad = m0.state_dict(), {n for n, q in m0.named_parameters() if q.requires_grad}
        r["moved"] = {k: [sum(not torch.equal(old[n], m1[n]) for n in grad if n.startswith(k)), sum(n.startswith(k) for n in grad)] for k in ("encoder.", "levels.")}
        r["still"] = sorted(n for n in grad if torch.equal(old[n], m1[n]))
        r["same_names"] = set(old) == set(m1)
    shutil.rmtree(d)
    return r


def t3_t6() -> tuple:
    from concurrent.futures import ThreadPoolExecutor
    base = ("--lr", "2e-5", "--seed")
    jobs = {"whole": ((*base, "42"), False), "resumed": ((*base, "42"), True), "other_seed": ((*base, "43"), False), "frozen": ((*base, "42", "--frozen"), False)}
    with ThreadPoolExecutor(int(os.environ.get("JOBS", 1))) as ex:
        x = {k: v.result() for k, v in {k: ex.submit(tiny, k, *g, resume=r) for k, (g, r) in jobs.items()}.items()}
    a, f, h = x["whole"]["moved"], x["frozen"]["moved"], {k: v["last_weights_sha256"] for k, v in x.items()}
    three = {"ok": x["whole"]["same_names"] and a["encoder."][0] == a["encoder."][1] > 80 and a["levels."] == [6, 6], "ctrl": f["encoder."][0] == 0 and f["levels."] == [6, 6], "moved, of": a, "frozen": f, "still": x["whole"]["still"][:8]}
    fine = all(not v["diverged"] and math.isfinite(v["best"]["ce"]) for v in x.values())
    return three, {"ok": h["whole"] == h["resumed"] and fine, "ctrl": h["other_seed"] != h["whole"], "main_memory_GB": max(v["main_memory_GB"] for v in x.values())}


def t7() -> dict:
    import tempfile
    global LIN
    keep, got = (S.OUT, LIN), {}

    def ask(run: str):
        try:
            return run in chosen()
        except SystemExit:
            return "stops"
    near, low, behind = (69, 55, 34), (55, 40, 20), (75, 56, 29)                       # N reads 53.8 in the mean and 32.7 at L3
    two, ours = lambda v: [(2e-5, 42, v), (2e-5, 43, v)], lambda v: [(1e-4, 42, v), (1e-4, 43, v)]
    beside = ours((70, 56, 34))
    cases = {"one run short": (two(near)[:1], beside), "finished": (two(near), beside), "a search needed, not allowed": (two(low), beside), "L3 behind, not allowed": (two(behind), beside), "a search under way": (two(low), beside),
             "searched": (two(low) + [(1e-4, 42, (68, 53, 32)), (5e-4, 42, (40, 30, 15)), (1e-4, 43, (68, 53, 32))], beside), "far below ours, not allowed": (two(near), ours((72, 58, 38))),
             "ours not finished": (two(near), ours((72, 58, 38))[:1]), "ours finished later": (two(near), ours((72, 58, 38)))}
    try:
        for case, (runs, theirs_) in cases.items():
            with tempfile.TemporaryDirectory() as t:
                S.OUT, LIN = Path(t) / "tm", Path(t) / "ours"
                for folder, name, xs in ((S.OUT, NAME, runs), (LIN, L.NAME, theirs_)):
                    for lr, s, v in xs:
                        d = folder / "runs" / name.format(lr, s)
                        d.mkdir(parents=True)
                        (d / "done.json").write_text(json.dumps({"run": d.name, "cfg": {"lr": lr, "seed": s, "smoke": None}, "diverged": None, "reread_ok": True, "wrong_image_ok": True, "top_ok": True, "top": 1, "miou": {"1": dict(zip(("L1", "L2", "L3"), v))}}))
                if case in ("a search under way", "searched"):
                    (S.OUT / SEARCH).write_text("")
                if case == "ours finished later":                                      # it was written down before
                    (S.OUT / REFERENCE).write_text(json.dumps({"runs": [], "selection": None}))
                got[case] = [ask(n) for n in (NAME.format(2e-5, 42), NAME.format(2e-5, 43), NAME.format(1e-4, 42), UPER[0])]
    finally:
        S.OUT, LIN = keep
    want = dict.fromkeys(cases, ["stops"] * 4) | dict.fromkeys(("finished", "ours not finished", "ours finished later"), [True, True, False, False]) | {"searched": [False, False, True, False]}
    return {"ok": got == want, "ctrl": got["one run short"] != got["finished"] and got["a search under way"] != got["searched"] and got["far below ours, not allowed"] != got["ours not finished"], "got": got}


def cmd_gate(a) -> int:
    import time
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    f = S.OUT / "gate.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    if res.get("code_sha256") != CODE:
        res = {}
    G = {"T1": t1, "T2": t2, "T4": t4, "T5": t5, "T7": t7, "T3,T6": t3_t6}
    for k in a.only.split("+") if a.only else G:
        t = time.time()
        r = G[k]()
        for q, x in zip(k.split(","), r if isinstance(r, tuple) else (r,)):
            res[q] = json.loads(json.dumps(x, default=lambda v: v.item()))            # numpy's truth values as such, never as text
            print(q, json.dumps(res[q]), f"{time.time() - t:.0f} s", flush=True)
    import terramind_ft as TF
    left = [q for k in G for q in k.split(",") if not (res.get(q, {}).get("ok") is True and res[q].get("ctrl") is True)]
    S.OUT.mkdir(parents=True, exist_ok=True)
    TF.put(f, res | {"when": TF.now(), "code_sha256": CODE, "ok": not left})
    print("gate", "PASS" if not left else f"not passed: {', '.join(left)}")
    return 0 if not left else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("gate", "cost", "arm", "train", "predict", "count", "ours", "read")}
    for n in ("cost", "train", "predict"):
        p[n].add_argument("--expect-gpu", required=True)
    p["gate"].add_argument("--only", default="", help="T1+T2, ... (T3 and T6 are one: T3,T6)")
    p["train"].add_argument("--lr", type=float, required=True)
    p["train"].add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    p["train"].add_argument("--smoke", choices=("cpu", "gpu"))
    p["train"].add_argument("--frozen", action="store_true", help="T3's control only: TerraMind-B frozen")
    p["train"].add_argument("--die-after", type=int, default=0)
    p["predict"].add_argument("--run", required=True)
    p["predict"].add_argument("--save", choices=SAVES, required=True)
    for n in ("count", "read"):
        p[n].add_argument("--stand-in", action="store_true", help="a rehearsal with stored runs; into a folder of its own")
    a = ap.parse_args()
    if a.cmd == "train" and a.frozen and not a.smoke:
        raise SystemExit("a frozen network is a control of the checks, not a run")
    return {"gate": cmd_gate, "cost": cmd_cost, "arm": cmd_arm, "train": cmd_train, "predict": cmd_predict, "count": cmd_count, "ours": cmd_ours, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
