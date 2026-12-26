#!/usr/bin/env python
"""Paper C: which part of our own recipe costs accuracy on MM-5B? One new arm between two that exist, all three on A100s:

    O     our pretrained decoder in the one-recipe loop, every weight trained       (the repeats of terramind_ft_same_lts4.py)
    O_a   the same network, loop and decoders, but rank-16 adapters, as in our own recipe, on a frozen decoder      (new, here)
    S     our own way: the same kind of adapters, map tokens, 8 votes               (stored)
O - O_a is what training every weight is worth, O_a - S what is left of our way of writing the map, with its training.
terramind_ft_same.py and terramind_ft_same_lts4.py do the work, unchanged. New here: the adapters (eo/finetune/lora.py, our recipe's own code) with
their own learning rate, the decoders' rates, and the read. The rule was written before any number of O_a (plan, Section 20).

    ref                                     CPU, `.venv`  our repo's own model with planted adapters, for A1
    gate                                    CPU  A1-A8, each with a control that must fail
    cost    --expect-gpu CARD               20 steps on training crops, then half against full precision; nothing saved or scored
    train   --lr X --seed S --expect-gpu CARD            (--smoke gpu|cpu)
    arm                                     CPU  the arm's next run, or its choice
    predict --run R --save score|loss --expect-gpu CARD  (--try: 64 selection crops of a smoke run, to walk through the step)
    count, read                             CPU
A1 the port with adapters gives our repo's hidden states, adapters planted alike (controls: without them; at another scale)
A2 at the start the features are O's bit for bit, and so are the decoders' first weights (controls: one planted adapter; the other seed)
A3 adapters and decoders train, everything else ends bit-identical (control: O, whose base moves)
A4 one step equals two optimizers run apart, 3e-3 and no decay for the adapters (control: one rate for both)
A5 the rates' rule at these rates, both ends included, and what is read when the hours end (control: another margin)
A6 every sentence comes out of planted numbers (control: another case's)
A7 a run stopped after an epoch and resumed ends at the same weights (control: the other seed)
A8 test maps only for the chosen runs of the finished arm (control: the answers change once the last run is there)
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

_B = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
os.environ.setdefault("TMFT_SAME_OUT", str(_B / "adapters"))
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np                                                                    # noqa: E402
import terramind_ft_same_lts4 as L                                                    # noqa: E402

S = L.S
LORA = HERE.parents[1] / "finetune" / "lora.py"
CODE = hashlib.sha256(Path(__file__).read_bytes() + LORA.read_bytes() + L.CODE.encode()).hexdigest()
RANK, ALPHA, LR = 16, 32, 3e-3                          # our own recipe's (conf/pretrain_vision/eo_seg/mm5b_s5.yaml, composed)
RATES = (1e-4, 5e-4, 2.5e-3)                            # the decoders'; one step beyond either end is 2e-5 or 1.25e-2
ARM, OVER = ("ours", "adapters"), "HOURS_OVER"
FIRST, A100 = S.BASE / "same", S.BASE / "same" / "a100"
SAVES = ("score", "loss")
swap_all = S.swap                                       # O's own: every weight


# ------------------------------------------------------------------------------------------------------- the network
def two_rates(plain):
    class AdamW(plain):
        """The loop's AdamW, with the adapters in a group of their own: their own rate on the loop's schedule, and no weight decay."""

        def __init__(self, params, lr, weight_decay):
            ps = [p for p in params if p.requires_grad]
            ad, de = ([p for p in ps if getattr(p, "adapter", False) is k] for k in (True, False))
            super().__init__([{"params": de, "weight_decay": weight_decay, "times": 1.0}, {"params": ad, "weight_decay": 0.0, "times": LR / lr}], lr=lr)

        def step(self, closure=None):                                                 # the loop gives every group the decoders' rate first
            keep = [g["lr"] for g in self.param_groups]
            for g in self.param_groups:
                g["lr"] = g["lr"] * g["times"]
            try:
                return super().step(closure)
            finally:
                for g, x in zip(self.param_groups, keep):
                    g["lr"] = x
    return AdamW


def swap(*_):
    """O's encoder in the loop, then the adapters on it, everything else in it frozen. Returns terramind_ft."""
    import torch
    from eo.finetune.lora import add_adapters
    TF = swap_all("ours", "pretrained")
    every = TF.build

    def build(source, decoder, levels=(1, 2, 3), seed=42, pretrained=True):
        m = every(source, decoder, levels, seed, pretrained)
        m.encoder.requires_grad_(False)
        rep = add_adapters(m.encoder, RANK, ALPHA)                                    # drawn after the decoders, whose first weights stay O's
        if rep["unique_projections"] != 7 * S.DEPTH or rep["wrap_sites"] != 7 * S.DEPTH:
            raise SystemExit(f"adapters on {rep['unique_projections']} projections, not on 7 in each of {S.DEPTH} layers")
        for n, p in m.encoder.named_parameters():
            p.adapter = "lora_" in n
        return m
    TF.build = build
    TF.run_name = lambda a: f"{ARM[0]}_{ARM[1]}_lr{a.lr:g}_s{a.seed}" + ("_smoke" if a.smoke else "")
    if torch.optim.AdamW.__qualname__ != "two_rates.<locals>.AdamW":
        torch.optim.AdamW = two_rates(torch.optim.AdamW)
    return TF


# ---------------------------------------------------------------------------------------------------------- the runs
def gated() -> None:
    g = json.loads((S.OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the checks have not passed on this version")


def rule(done: dict, over: bool = False, **kw) -> dict:
    """O's rule at this arm's rates. When the hours are over: the best mean of two among the rates that have both seeds, and what is missing."""
    keep, S.RATES = S.RATES, RATES
    try:
        r = S.decide(done, True, **kw)
    finally:
        S.RATES = keep
    if "choice" in r or not over:
        return r
    two = sorted((x for x, s in done if s == 42 and (x, 43) in done), key=lambda x: -(done[x, 42][0] + done[x, 43][0]))
    if not two:
        return r
    tried = sorted({x for x, _ in done}, key=lambda x: -done[x, 42][0])
    return {"choice": two[0], "seeds": [42, 43], "tried": tried, "close": two, "at_an_end": two[0] in (min(tried), max(tried)), "missing": list(r["run"])}


def state(**kw) -> dict:
    return rule(S.finished(*ARM), over=(S.OUT / OVER).exists(), **kw)


def chosen() -> list:
    r = state()
    if "choice" not in r:
        raise SystemExit("the arm is not finished")
    return [f"{ARM[0]}_{ARM[1]}_lr{r['choice']:g}_s{s}" for s in r["seeds"]]


def cmd_train(a) -> int:
    L.here()
    if not a.smoke:
        gated()
        r = state()
        if (a.lr, a.seed) != tuple(r.get("run", ())) and not (S.OUT / "runs" / f"{ARM[0]}_{ARM[1]}_lr{a.lr:g}_s{a.seed}").exists():
            raise SystemExit(f"not the rule's next run: {r}")
    TF = swap()
    return TF.cmd_train(argparse.Namespace(cmd="train", way="all", decoder="upernet", lr=a.lr, schedule="fixed", seed=a.seed, input="tokens", levels=[1, 2, 3], smoke=a.smoke,
                                           repeat=False, die_after=a.die_after, expect_gpu=a.expect_gpu, net=ARM[0], start=ARM[1], adapters=[RANK, ALPHA, LR, 0.0], added_by=CODE))


def cmd_arm(a) -> int:
    r = state()
    print(f"--lr {r['run'][0]:g} --seed {r['run'][1]}" if "run" in r else "CHOICE " + json.dumps(r))
    return 0


def cmd_cost(a) -> int:
    L.here()
    S.swap = swap
    return S.cmd_cost(argparse.Namespace(net=ARM[0], start=ARM[1], expect_gpu=a.expect_gpu))


def cmd_predict(a) -> int:
    L.here()
    if a.run.endswith("_smoke") != a.try_:
        raise SystemExit("a smoke run is only tried, and only a smoke run is")
    if not a.try_:
        gated()
        if a.run not in chosen():
            raise SystemExit("test maps are written for the chosen runs of the finished arm only")
    swap()
    import torch
    import terramind_ft_read as RD
    build = RD.TF.build

    def full(*x, **k):                                                                # importing terratorch lowers the precision
        m = build(*x, **k)
        torch.set_float32_matmul_precision("highest")
        return m
    RD.TF.build = full
    return RD.cmd_predict(argparse.Namespace(run=a.run, split="val" if a.try_ else "test", save=a.save, draws=False, limit=64 if a.try_ else 0, expect_gpu=a.expect_gpu))


def cmd_count(a) -> int:
    """This arm's counts, and for both networks the pixels that contradict the tree where L3 is wrong (Section 21's measure)."""
    import terramind_ft_among_wrong as AW
    for n in chosen():
        for save in SAVES:
            S.cmd_count(argparse.Namespace(who=f"{n}@{save}"))
    AW.BASE = S.BASE
    for who, runs, folder in (("adapters", chosen(), S.OUT), ("every", every_runs()[0], every_runs()[1])):
        AW.cmd_count(argparse.Namespace(o=runs[:2], folder=folder, out=S.OUT / f"among_wrong_{who}"))
    return 0


# -------------------------------------------------------------------------------------------------------- the words
EVERY = {"higher": "Under this recipe, training every weight instead of adapters raises our decoder's L3 score",
         "lower": "Under this recipe, our decoder scores higher at L3 with adapters than with every weight trained",
         "within the bar": "Under this recipe, training every weight instead of adapters changes our decoder's L3 score by less than 3 points",
         "not found": "Under this recipe, we did not find a difference at L3 between training every weight and training adapters, and one of 3 points or more is not ruled out"}
REST = {"higher": "With adapters in both, our decoder scores higher at L3 with pixels from UPerNet decoders than with our way of writing the map, with its training",
        "lower": "With adapters in both, our decoder scores higher at L3 with our way of writing the map, with its training, than with pixels from UPerNet decoders",
        "within the bar": "With adapters in both, our way of writing the map, with its training, changes our decoder's L3 score by less than 3 points",
        "not found": "With adapters in both, we did not find a difference at L3 between pixels from UPerNet decoders and our way of writing the map, with its training, and one of 3 points or more is not ruled out"}
PAIRS = {"every weight minus adapters": ("all", "ad"), "adapters minus our own way": ("ad", "own"), "every weight minus our own way": ("all", "own")}
CLEAR = {(True, True): "Both clear the bar", (True, False): "Only the first clears the bar", (False, True): "Only the second clears the bar",
         (False, False): "Neither part alone is shown to account for the difference"}
CARDS = ("the parts", "levels fit the tree, every weight against adapters", "contradictions where L3 is wrong, every weight against adapters")
CROSS = " (every weight on the TITAN V, adapters on A100s; the change of card is part of the difference)"
OFF = "no finding (the interval is off 0, but within a seed gap)"
ONE, VOTE = ("one coarse-to-fine sequence", ""), ("our vote of 8 sequences", ", and the vote draws 8 samples where the heads make one pass")
HEADS = {"fewer": "Our three parallel heads contradict themselves less with every weight trained than with adapters", "more": "Our three parallel heads contradict themselves more with every weight trained than with adapters",
         "no difference found": "We found no difference between every weight and adapters in how often our three parallel heads contradict themselves", OFF: f"Every weight against adapters, contradictions of our three parallel heads: {OFF}"}
STILL = ". Output, decoder, loss, length and optimizer still differ{}"
WRITE = {"fewer": "With adapters in both, {} contradicts itself less than three parallel heads on our network" + STILL, "more": "With adapters in both, {} contradicts itself more than three parallel heads on our network" + STILL,
         "no difference found": "With adapters in both, we found no difference in contradictions between {} and three parallel heads on our network" + STILL, OFF: f"With adapters in both, {{}} against three parallel heads on our network, contradictions: {OFF}" + STILL}


def parts(D: dict) -> str:
    """The two differences add up to the whole; each is named only where it clears the bar."""
    a, b, t = (D[n]["miou3"] for n in PAIRS)
    whole = S.size(t)
    head = "" if whole == "higher" else "On these cards every weight does not clear the bar over our own way, so the parts have no whole to explain. "
    text = f"Every weight reads {t['difference']:+.1f} points against our own way at L3: {a['difference']:+.1f} with every weight instead of adapters, {b['difference']:+.1f} with pixels from UPerNet decoders instead of our way of writing the map, with its training"
    return head + text + ". " + CLEAR[tuple(S.size(c) in ("higher", "lower") for c in (a, b))]


def one_save(m: dict, RD) -> dict:
    """m: arm -> terramind_ft_read.mean's. The three differences and their words at one save."""
    D = {n: {k: RD.compare(m[x], m[y], k) for k in S.KEYS} for n, (x, y) in PAIRS.items()}
    a, b, _ = PAIRS
    return {"differences": D, "words": {"every weight or adapters": S.say(EVERY, D[a]["miou3"]), "our way of writing the map": S.say(REST, D[b]["miou3"]), "the parts": parts(D),
                                        "levels fit the tree, every weight against adapters": S.fits_tree(D[a]["agree"], RD), "levels fit the tree, adapters against our separate maps": S.fits_tree(D[b]["agree"], RD)}}


def with_cards(words: dict, missing: bool) -> dict:
    """Without the repeats, every sentence that uses O names the cards; the first one does so in cards()."""
    return {k: x + CROSS if missing and k in CARDS else x for k, x in words.items()}


def cards(here: str, titan: str, missing: bool) -> str:
    """The sentence on every weight against adapters. O's repeats on A100s give it; its runs from the TITAN V are quoted where they say something else."""
    if missing:
        return titan + CROSS
    return here if here == titan else f"With every weight trained on A100s too: {here} | With the first part's runs from the TITAN V: {titan}{CROSS}"


# --------------------------------------------------------------------------------------------------------- the read
def every_runs(titan: bool = False) -> tuple:
    """O's two runs and their folder: the repeats on A100s if both are there, else (or if asked) the first part's from the TITAN V."""
    rate = json.loads((FIRST / "read_first_part.json").read_text())["runs"]["ours"]
    here = [A100 / "runs" / n / "done.json" for n in rate]
    return (rate, FIRST) if titan or not all(p.exists() for p in here) else (rate, A100)


def contradictions(W, sv: str) -> dict:
    """Of the pixels where L3 is wrong, the share whose levels contradict the tree: every weight and our sequences against adapters."""
    import terramind_ft_among_wrong as AW
    z = {}
    for who in ("adapters", "every"):
        z[who] = dict(np.load(S.OUT / f"among_wrong_{who}" / "among_wrong.npz"))
        if str(z[who]["code"]) != AW.CODE or z[who]["o"].tolist() != (chosen() if who == "adapters" else every_runs()[0])[:2]:
            raise SystemExit("the read is invalid: contradictions counted by another version or for other runs")
    own = lambda x: AW.averaged(lambda s: [(z[x][f"O|{sv}|{s}"][:, 3], z[x][f"O|{sv}|{s}"][:, 2])], W)
    c = AW.compared(z["adapters"], sv, W)
    bad = lambda x: float(np.mean([z[x][f"O|{sv}|{s}"][:, 0].sum() for s in AW.SEEDS]))
    out = {"heads": (AW.RD.compare(own("every"), own("adapters"), "x"), (bad("every"), bad("adapters"))), "seq": (c["seq_L3"], c["wrong"]["seq"]), "vote": (c["vote_L3"], c["wrong"]["vote"])}
    say = {"heads": lambda w: HEADS[w], "seq": lambda w: WRITE[w].format(*ONE), "vote": lambda w: WRITE[w].format(*VOTE)}
    return {k: {"words": say[k](AW.word(x)) + AW.noted(x, w), "difference": x, "size": AW.size(x)} for k, (x, w) in out.items()}


def cmd_read(a) -> int:
    gated()
    import terramind_ft as TF
    import terramind_ft_read as RD
    ad, (all_, where), (first, _) = chosen(), every_runs(), every_runs(titan=True)
    missing = where != A100
    if missing and not a.missing:
        raise SystemExit("every weight was not repeated on A100s; --missing reads with its runs from the TITAN V")
    ref = {s: json.loads((S.BASE / "runs" / S.STORED.format(s) / "done.json").read_text()) for s in (42, 43, 44)}
    folder = {**{n: S.OUT for n in ad}, **{n: where for n in all_}}
    done = {n: json.loads((f / "runs" / n / "done.json").read_text()) for n, f in folder.items()}
    bad = [n for n, d in done.items() if d["views"] != ref[d["cfg"]["seed"]]["views"] or d["code_sha256"] != ref[42]["code_sha256"] or ("A100" not in d["gpu"] and not (missing and n in all_) and not a.stand_in)]
    bad += [n for n in ad if done[n]["cfg"].get("adapters") != [RANK, ALPHA, LR, 0.0] and not a.stand_in]
    if bad:
        raise SystemExit(f"the read is invalid: other crops, another loop, another card or other adapters: {bad}")
    W = RD.R.boot_weights(RD.SCENES)

    def stats(who: str, f: Path, way: str = "alone") -> dict:
        RD.COUNTS = f / "counts"
        return RD.stats(RD.load(who, way), W)
    out, tv, con = {}, {}, {}
    for sv in SAVES:
        st = {"ad": [stats(f"{n}@{sv}", S.OUT) for n in ad], "all": [stats(f"{n}@{sv}", where) for n in all_]}
        wrong = {n: stats(f"{n}@{sv}", f, "wrong")["miou3"][0] / max(x["miou3"][0], 1e-9) for k, ns, f in (("ad", ad, S.OUT), ("all", all_, where)) for n, x in zip(ns, st[k])}
        if max(wrong.values()) >= 0.5:
            raise SystemExit(f"the read is invalid: another crop's tokens read too well: {wrong}")
        m = {k: RD.mean(v) for k, v in st.items()} | {"own": RD.mean([stats(o, S.BASE) for o in RD.OURS]), "own_seq": RD.mean([stats(o, S.BASE, "sequence") for o in RD.OURS])}
        out[sv] = one_save(m, RD) | {"seeds": {k: {q: v[q]["seeds"] for q in S.KEYS} for k, v in m.items()}, "another_crop_share": wrong}
        out[sv]["free"] = {w: {k: {q: x["seeds"] for q, x in RD.mean([stats(n if k == "own" else f"{n}@{sv}", f, w) for n in ns]).items() if q in S.KEYS}
                               for k, ns, f in (("ad", ad, S.OUT), ("all", all_, where), ("own", list(RD.OURS), S.BASE))} for w in ("tree", "path")}
        tv[sv] = one_save(m | {"all": RD.mean([stats(f"{n}@{sv}", FIRST) for n in first])}, RD)
        con[sv] = contradictions(W, sv)
    q, e, w = state(), "every weight or adapters", "our way of writing the map"
    said = lambda r, k: S.both(r["score"]["words"][k], r["loss"]["words"][k])
    words = {e: cards(said(out, e), said(tv, e), missing), w: said(out, w), "the parts": said(out, "the parts")} | {k: said(out, k) for k in out["score"]["words"] if k.startswith("levels fit")}
    words |= {f"contradictions where L3 is wrong, {t}": S.both(con["score"][k]["words"], con["loss"][k]["words"]) for k, t in (("heads", "every weight against adapters"), ("seq", "one sequence against adapters"), ("vote", "the vote of 8 against adapters"))}
    words = with_cards(words, missing)
    if len(ad) > 2:
        words["seeds"] = "The scores with adapters use three seeds, the contradictions two (42 and 43)"
    if "missing" in q:
        words["the search"] = f"The hours ended before rate {q['missing'][0]:g}, seed {q['missing'][1]} ran; the choice is among the rates with both seeds"
    TF.put(S.OUT / "read.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "runs": {"ad": ad, "all": all_}, "every_weight_from": str(where), "words": words, "rate": q, "saves": out, "titan_v": tv,
                                 "contradictions": con, "stand_in": a.stand_in})
    name = lambda s: "Best-scoring" if s == "score" else "Lowest-loss"
    md = [f"# Every weight against adapters, on our decoder ({TF.now()}; MM-5B's 3,389 test crops, a further look at them)", ""] + [f"- **{k}:** {x}" for k, x in words.items()]
    md += S.beside(out, tuple(PAIRS)) + S.beside(tv, tuple(PAIRS)[:1], ", every weight from the TITAN V")
    md += [f"- *contradictions where L3 is wrong, {k}, {name(s).lower()} save:* {con[s][k]['size']}" for k in ("heads", "seq", "vote") for s in SAVES]
    md += [f"- *the decoders' rate with adapters:* {q['choice']:g}, seeds {q['seeds']}, tried {sorted(q['tried'])}" + ("; **still the best at the end of the range**" if q["at_an_end"] else "") + "; the adapters' own rate, 3e-3, is our recipe's and was not searched here",
           "- *cards:* every weight " + ("on the TITAN V, adapters on A100s" if missing else "and adapters on A100s") + "; our own way was trained and wrote its tokens on A100s, and its maps are decoded alike on either workstation card", S.HEAD_TEST]
    title = {"all": "O, every weight", "ad": "O_a, adapters", "own": "S, our own way, each level alone", "own_seq": "S, our own way, coarse to fine, the vote of 8"}
    row = lambda s: " | ".join(" / ".join(f"{z:.{3 if k == 'agree' else 1}f}" for z in s[k]) for k in S.KEYS)
    for sv, r in out.items():
        md += ["", f"## {name(sv)} save, seed by seed", "", "| | L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % |", "|---" * 7 + "|"]
        md += [f"| {title[k]} | {row(r['seeds'][k])} |" for k in title] + [f"| {title[k]}, {'parents from the tree' if w == 'tree' else 'best path'} | {row(s)} |" for w, x in r["free"].items() for k, s in x.items()]
        for n, x in r["differences"].items():
            md += ["", f"**{n}**: " + "; ".join(f"{k} {c['difference']:+.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}], seed gap {c['largest_seed_gap']:.3f}" for k, c in x.items())]
    (S.OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# --------------------------------------------------------------------------------------------------------- the gate
def cmd_ref(a) -> int:
    """`.venv`: our repo's dataset, transformers' model and our recipe's add_adapters, planted adapters, on four selection crops."""
    import torch
    from eo.finetune.lora import add_adapters
    from transformers import LlamaForCausalLM
    import consistency_step6_pix as PX
    ds = PX.e6_dataset("val")
    views = [int(v) for v in np.sort(ds.views.view)[[3, 500, 1000, 1700]]]
    x = [ds.head_input(v) for v in views]
    ids, pos, am = (torch.stack([q[k] for q in x]) for k in ("input_ids", "position_ids", "attention_mask"))
    m = LlamaForCausalLM.from_pretrained(S.N6, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    add_adapters(m, RANK, ALPHA)
    rng, planted = np.random.default_rng(0), {}
    for n, p in m.named_parameters():
        if "lora_" in n:
            planted[n.removeprefix("model.")] = v = rng.normal(0, 0.02, tuple(p.shape)).astype(np.float32)
            p.data.copy_(torch.from_numpy(v))
    with torch.no_grad():
        h = torch.stack([m.model(input_ids=ids, position_ids=pos, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states[i] for i in S.TAKE]).numpy()
    S.OUT.mkdir(parents=True, exist_ok=True)
    np.savez(S.OUT / "ref.npz", views=np.array(views), ids=ids.numpy(), states=h[:, :, S.COPY:S.COPY + 196], **planted)
    print("ref", h.shape, len(planted), "adapter tensors")
    return 0


def a1() -> dict:
    import torch
    z, TF = np.load(S.OUT / "ref.npz"), swap()
    D, m = TF.Data("tokens"), TF.build("tokens", "upernet").eval()
    names = [n for n, _ in m.encoder.named_parameters() if "lora_" in n]
    for n, p in m.encoder.named_parameters():
        if n in names:
            p.data.copy_(torch.from_numpy(z[n]))
    x = torch.from_numpy(np.stack([D.image(v) for v in z["views"]]))
    lin = [q for q in m.encoder.modules() if hasattr(q, "lora_A")]

    def error(scale: float) -> float:
        for q in lin:
            q.scale = scale
        with torch.no_grad():
            f = m.encoder(x)
        return float(max(np.linalg.norm(f[j].numpy() - s) / np.linalg.norm(s) for j, s in zip((2, 5, 8, 11), z["states"])))
    r = {"tensors": len(names), "error": error(ALPHA / RANK), "without": error(0.0), "at half the scale": error(ALPHA / RANK / 2)}
    return {"ok": r["error"] < 1e-4 and set(names) == set(z.files) - {"views", "ids", "states"} and len(names) == 14 * S.DEPTH, "ctrl": min(r["without"], r["at half the scale"]) > 100 * max(r["error"], 1e-6), **r}


def a2() -> dict:
    import torch
    m = swap().build("tokens", "upernet").eval()
    o, o43 = (swap_all("ours", "pretrained").build("tokens", "upernet", (1, 2, 3), s).eval() for s in (42, 43))
    x = torch.randint(0, 15360, (2, 14, 14), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        f, g = m.encoder(x), o.encoder(x)
        same = all(torch.equal(p, q) for p, q in zip(f, g))
        m.encoder.layers[3].mlp["up_proj"].lora_B[5, 0] = 0.5
        moved = not torch.equal(m.encoder(x)[11], g[11])
    dec = lambda q: [p for p in q.levels.state_dict().values()]
    equal = lambda p, q: [torch.equal(a, b) for a, b in zip(dec(p), dec(q))]
    return {"ok": same and all(equal(m, o)) and len(dec(m)) == len(dec(o)) > 100, "ctrl": moved and not all(equal(m, o43)), "decoder_tensors": len(dec(m))}


def a4() -> dict:
    import torch
    make = lambda: [torch.nn.Parameter(torch.randn(6, 5, generator=torch.Generator().manual_seed(i))) for i in range(3)]
    grads = lambda t: [torch.randn(6, 5, generator=torch.Generator().manual_seed(100 * t + i)) for i in range(3)]
    plain = next(c for c in torch.optim.AdamW.__mro__ if c.__qualname__ == "AdamW")          # torch's own, also after swap()
    ours, apart, one = make(), make(), make()
    for p, k in zip(ours, (True, False, True)):
        p.adapter = k
    lr, f = 5e-4, lambda t: (0.5, 1.0, 0.25)[t]
    mine = two_rates(plain)(ours, lr=lr, weight_decay=0.05)
    two = plain([apart[0], apart[2]], lr=LR, weight_decay=0.0), plain([apart[1]], lr=lr, weight_decay=0.05)
    single = plain(one, lr=lr, weight_decay=0.05)
    for t in range(3):
        for ps in (ours, apart, one):
            for p, g in zip(ps, grads(t)):
                p.grad = g.clone()
        for o, base in ((mine, lr), (two[0], LR), (two[1], lr), (single, lr)):
            for g in o.param_groups:
                g["lr"] = base * f(t)
            o.step()
    e = lambda a, b: max(float((p - q).abs().max()) for p, q in zip(a, b))
    return {"ok": e(ours, apart) < 1e-7 and [round(g["lr"], 12) for g in mine.param_groups] == [lr * 0.25] * 2, "ctrl": e(ours, one) > 1e-3, "error": e(ours, apart)}


def a5() -> dict:
    def play(f, **kw):
        done, order = {}, []
        for _ in range(14):
            r = rule(done, **kw)
            if "choice" in r:
                return r, order, done
            order.append(r["run"])
            done[r["run"]] = f(*r["run"])
        raise RuntimeError("no choice")
    hill = lambda top, slope=4.0, s43=0.0: lambda lr, s: (50 - slope * abs(math.log(lr / top) / math.log(5)) + (s43 if s == 43 else 0),) * 2
    a, oa, da = play(hill(5e-4))
    b, ob, _ = play(hill(2e-5))
    c, oc, _ = play(hill(1.25e-2))
    d, od, _ = play(hill(5e-4, s43=3.5))
    e, oe, _ = play(hill(5e-4, 2.0))
    turned = lambda lr, s: ((52.0 if lr == 2.5e-3 else 50.0 if lr == 5e-4 else 40.0) + (6.0 if s == 43 and lr == 5e-4 else 0.0), 30.0)
    g, _, _ = play(turned)
    h, _, _ = play(turned, margin=1.0)
    cut = {k: v for k, v in da.items() if k[1] == 42}
    one = rule(cut, over=True)                                                        # no rate has both seeds: nothing to read
    part = {(1e-4, 42): (47, 30), (5e-4, 42): (50, 30), (2.5e-3, 42): (49, 30), (5e-4, 43): (48, 30)}
    over, open_ = rule(part, over=True), rule(part)
    ok = (a["choice"], len(oa)) == (5e-4, 4) and (b["choice"], ob[3], b["at_an_end"]) == (2e-5, (2e-5, 42), True) and (c["choice"], oc[3], c["at_an_end"]) == (1.25e-2, (1.25e-2, 42), True) \
        and d["seeds"] == [42, 43, 44] and od[-1] == (5e-4, 44) and (e["choice"], len(oe)) == (5e-4, 6) and g["choice"] == 5e-4 and "run" in one \
        and (over["choice"], over["missing"], over["seeds"]) == (5e-4, [2.5e-3, 43], [42, 43]) and open_["run"] == (2.5e-3, 43) and S.RATES == (2e-5, 1e-4, 5e-4)
    return {"ok": ok, "ctrl": h["choice"] == 2.5e-3 and "missing" not in a, "runs": [len(x) for x in (oa, ob, oc, od, oe)]}


def a6() -> dict:
    import terramind_ft_read as RD
    n, z = 1000, np.random.default_rng(0)
    e = {k: z.normal(0, 0.8, n) for k in ("all", "ad", "own")}

    def arm(k, l3, gap=0.4, agree=0.9, wide=1.0):
        q = lambda v, w: {"point": float(np.mean(v)), "reps": np.mean(v) + w * e[k], "seeds": [float(x) for x in v]}
        return {x: q([l3 - gap / 2, l3 + gap / 2], wide) for x in S.KEYS if x != "agree"} | {"agree": q([agree, agree], 0.002)}
    play = lambda o, oa, s=23.6, **kw: list(one_save({"all": arm("all", o, agree=0.95, **kw), "ad": arm("ad", oa, agree=0.95, **kw), "own": arm("own", s, agree=0.80)}, RD)["words"].values())
    got = {"all in the adapters": play(33.5, 24.0), "all in the writing": play(33.5, 33.1), "half and half": play(33.5, 28.5), "neither alone": play(33.5, 28.5, gap=6.0),
           "adapters better": play(33.5, 38.0), "our writing better": play(33.5, 19.0), "wide": play(33.5, 33.0, wide=4.0), "no whole": play(24.0, 23.8)}
    small = ", but under 3 points: not a finding"
    want = {"all in the adapters": (EVERY["higher"], REST["within the bar"], (True, False)), "all in the writing": (EVERY["within the bar"], REST["higher"], (False, True)), "half and half": (EVERY["higher"], REST["higher"], (True, True)),
            "neither alone": (EVERY["higher"] + ", but within a seed gap: not a finding", REST["higher"] + ", but within a seed gap: not a finding", (False, False)), "adapters better": (EVERY["lower"], REST["higher"], (True, True)),
            "our writing better": (EVERY["higher"], REST["lower"], (True, True)), "wide": (EVERY["not found"], REST["higher"], (False, True)), "no whole": (EVERY["within the bar"], REST["within the bar"], (False, False))}
    ok = {k: got[k][:2] == list(w[:2]) and got[k][2].endswith(CLEAR[w[2]]) and got[k][2].startswith("On these cards") == (k == "no whole") for k, w in want.items()}
    ok["the parts add up"] = "+9.9 points against our own way at L3: +9.5 with every weight" in got["all in the adapters"][2] and ", +0.4 with pixels" in got["all in the adapters"][2]
    ok["agreement"] = got["all in the adapters"][3:] == ["as consistent", "more consistent"]
    ok["a small lead"] = S.say(EVERY, {"difference": 2.0, "ci": [1, 3], "largest_seed_gap": 0.5, "over_gaps": True}) == EVERY["higher"] + small
    ok["cards"] = [cards("a", "a", False), cards("a", "b", False), cards("a", "b", True)] == ["a", f"With every weight trained on A100s too: a | With the first part's runs from the TITAN V: b{CROSS}", "b" + CROSS]
    texts = [*EVERY.values(), *REST.values(), *HEADS.values(), *(x.format(*w) for x in WRITE.values() for w in (ONE, VOTE)), *CLEAR.values()]
    ok["all sentences differ"] = len(set(texts)) == len(texts) == 24
    sided = {"difference": -1.5, "ci": [-4, 1], "largest_seed_gap": 0.5, "over_gaps": True}      # c-consistency's case: a cost of 3 or more is ruled out here, a gain is not
    ok["not found names no side"] = all(S.say(T, sided) == T["not found"] and "cost" not in T["not found"] for T in (EVERY, REST))

    def true(d, lo, hi, gap):
        """A sentence's own conditions, asked of the numbers it was given."""
        t = S.say(EVERY, {"difference": d, "ci": [lo, hi], "largest_seed_gap": gap, "over_gaps": abs(d) > gap})
        far = max(abs(lo), abs(hi)) >= 3 or gap >= 3
        if t == EVERY["not found"] or t == EVERY["within the bar"]:
            return lo <= 0 <= hi and far == (t == EVERY["not found"])
        return not lo <= 0 <= hi and t.startswith(EVERY["higher" if d > 0 else "lower"]) and ("not a finding" in t) == (abs(d) < 3 or abs(d) <= gap)
    y = np.random.default_rng(1)
    draw = [(d, d - a, d + b, g) for d, a, b, g in zip(y.normal(0, 4, 4000), y.exponential(2.5, 4000), y.exponential(2.5, 4000), y.exponential(1.5, 4000))]
    ok["4,000 random intervals, every sentence true"] = all(true(*q) for q in draw)
    full = dict.fromkeys(("every weight or adapters", *CARDS, "our way of writing the map"), "x")
    ok["cards in every sentence that uses O"] = with_cards(full, False) == full and with_cards(full, True) == {k: "x" + CROSS if k in CARDS else "x" for k in full}
    ok["no sentence claims more than its reading"] = all(("less than" in t or "less with" in t) == (w == "fewer") and ("more than" in t or "more with" in t) == (w == "more") for T in (HEADS, WRITE) for w, t in T.items())
    return {"ok": all(ok.values()), "ctrl": got["all in the adapters"][:2] != got["all in the writing"][:2] and CLEAR[True, False] not in got["half and half"][2], "failed": [k for k, v in ok.items() if not v], "got": got["half and half"]}


def tiny(tag: str, *args, resume: bool = False, every: bool = False) -> dict:
    """Two epochs of two steps on the CPU, in this gate's own scratch folder. With the weights that moved."""
    import shutil
    import subprocess
    import torch
    d = S.OUT / "gate_smoke" / tag
    if d.exists():
        shutil.rmtree(d)
    env = {**os.environ, "TMFT_SAME_OUT": str(d), "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""}
    env.pop("TMFT_OUT")
    prog = "import sys; sys.path.insert(0, %r); import terramind_ft_adapters as A, argparse; A.L.here(); raise SystemExit(A.S.cmd_train(argparse.Namespace(net='ours', start='pretrained', lr=1e-4, seed=42, smoke='cpu', die_after=0, expect_gpu='none')))" % str(HERE)
    go = lambda *x: subprocess.run([sys.executable, "-c", prog] if every else [sys.executable, __file__, "train", *args, "--smoke", "cpu", "--expect-gpu", "none", *x], env=env, capture_output=True, text=True)
    if resume:
        z = go("--die-after", "1")
        assert z.returncode == 9, z.stderr[-3000:]
    z = go()
    if z.returncode or (resume and "resumed after epoch 1" not in z.stdout):
        raise SystemExit(f"{tag}: rc {z.returncode}\n{z.stdout[-1000:]}\n{z.stderr[-3000:]}")
    p = next((d / "runs").glob("*/done.json"))
    r = json.loads(p.read_text())
    if tag in ("whole", "every"):
        L.here()
        m0 = (swap_all("ours", "pretrained") if every else swap()).build("tokens", "upernet", (1, 2, 3), 42).state_dict()
        m1 = torch.load(p.parent / "last.pt", map_location="cpu", weights_only=False)["model"]
        kind = lambda n: "decoders" if n.startswith("levels.") else "adapters" if "lora_" in n else "the rest"
        r["moved"] = {k: [sum(not torch.equal(m0[n], m1[n]) for n in m0 if kind(n) == k), sum(kind(n) == k for n in m0)] for k in ("adapters", "decoders", "the rest")}
        r["same_names"] = set(m0) == set(m1)
    shutil.rmtree(d)
    return r


def a3_a7() -> tuple:
    from concurrent.futures import ThreadPoolExecutor
    jobs = {"whole": dict(args=("--lr", "1e-4", "--seed", "42")), "resumed": dict(args=("--lr", "1e-4", "--seed", "42"), resume=True), "other_seed": dict(args=("--lr", "1e-4", "--seed", "43")), "every": dict(args=(), every=True)}
    with ThreadPoolExecutor(int(os.environ.get("JOBS", 1))) as ex:
        q = {k: ex.submit(tiny, k, *v.pop("args"), **v) for k, v in jobs.items()}
        x = {k: v.result() for k, v in q.items()}
    a, o, h = x["whole"]["moved"], x["every"]["moved"], {k: v["last_weights_sha256"] for k, v in x.items()}
    three = {"ok": x["whole"]["same_names"] and a["adapters"] == [14 * S.DEPTH] * 2 and a["the rest"][0] == 0 and a["the rest"][1] == 263 and a["decoders"][0] > 0.9 * a["decoders"][1], "ctrl": o["the rest"][0] > 200, "moved, of": a, "O": o}
    fine = all(v["encoder_moved"] and not v["diverged"] and math.isfinite(v["best"]["ce"]) for v in x.values())
    return three, {"ok": h["whole"] == h["resumed"] and fine, "ctrl": h["other_seed"] != h["whole"] and x["every"]["init_sha256"] != x["whole"]["init_sha256"], "main_memory_GB": max(v["main_memory_GB"] for v in x.values())}


def a8() -> dict:
    import tempfile
    keep, got = S.OUT, {}

    def ask(run: str):
        try:
            return run in chosen()
        except SystemExit:
            return "stops"
    try:
        for case in ("one run short", "finished", "hours over"):
            with tempfile.TemporaryDirectory() as t:
                S.OUT = Path(t)
                for lr, s, v in ((1e-4, 42, 1), (5e-4, 42, 9), (2.5e-3, 42, 8), (5e-4, 43, 9)) + (((2.5e-3, 43, 8),) if case == "finished" else ()):
                    d = S.OUT / "runs" / f"ours_adapters_lr{lr:g}_s{s}"
                    d.mkdir(parents=True)
                    (d / "done.json").write_text(json.dumps({"run": d.name, "cfg": {"lr": lr, "seed": s, "smoke": None}, "diverged": None, "reread_ok": True, "wrong_image_ok": True, "top_ok": True, "top": 1, "miou": {"1": {"L1": v, "L2": v, "L3": v}}}))
                if case == "hours over":
                    (S.OUT / OVER).write_text("")
                got[case] = [ask(n) for n in ("ours_adapters_lr0.0005_s42", "ours_adapters_lr0.0005_s43", "ours_adapters_lr0.0025_s42", "ours_pretrained_lr0.0001_s42")]
    finally:
        S.OUT = keep
    want = {"one run short": ["stops"] * 4, "finished": [True, True, False, False], "hours over": [True, True, False, False]}
    return {"ok": got == want, "ctrl": got["one run short"] != got["finished"], "got": got}


def cmd_gate(a) -> int:
    import time
    import torch
    L.here()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    f = S.OUT / "gate.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    if res.get("code_sha256") != CODE:
        res = {}
    G = {"A1": a1, "A2": a2, "A4": a4, "A5": a5, "A6": a6, "A8": a8, "A3,A7": a3_a7}
    for k in a.only.split("+") if a.only else G:
        t = time.time()
        r = G[k]()
        for q, x in zip(k.split(","), r if isinstance(r, tuple) else (r,)):
            res[q] = json.loads(json.dumps(x, default=str))
            print(q, json.dumps(res[q]), f"{time.time() - t:.0f} s", flush=True)
    import terramind_ft as TF
    names = [q for k in G for q in k.split(",")]
    left = [k for k in names if not (res.get(k, {}).get("ok") and res[k].get("ctrl"))]
    TF.put(f, res | {"when": TF.now(), "where": "lts4" if L.SITE else "workstation", "code_sha256": CODE, "ok": not left})
    print("gate", "PASS" if not left else f"not passed: {', '.join(left)}")
    return 0 if not left else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("ref", "gate", "cost", "train", "arm", "predict", "count", "read")}
    for n in ("cost", "train", "predict"):
        p[n].add_argument("--expect-gpu", required=True)
    p["gate"].add_argument("--only", default="", help="A1+A2, ... (A3 and A7 are one: A3,A7)")
    p["train"].add_argument("--lr", type=float, required=True)
    p["train"].add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    p["train"].add_argument("--smoke", choices=("cpu", "gpu"))
    p["train"].add_argument("--die-after", type=int, default=0)
    p["predict"].add_argument("--run", required=True)
    p["predict"].add_argument("--save", choices=SAVES, required=True)
    p["predict"].add_argument("--try", dest="try_", action="store_true")
    p["read"].add_argument("--missing", action="store_true", help="every weight was not repeated on A100s: its runs from the TITAN V, named in the sentence")
    p["read"].add_argument("--stand-in", action="store_true", help="a rehearsal with stored runs; into a folder of its own")
    a = ap.parse_args()
    return {"ref": cmd_ref, "gate": cmd_gate, "cost": cmd_cost, "train": cmd_train, "arm": cmd_arm, "predict": cmd_predict, "count": cmd_count, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
