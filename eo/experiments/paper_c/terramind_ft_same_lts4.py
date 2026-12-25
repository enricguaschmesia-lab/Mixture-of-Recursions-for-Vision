#!/usr/bin/env python
"""Paper C: the second part of terramind_ft_same.py on the cluster's A100s: both networks from random weights, and both pretrained arms once
more at their chosen rates, so that what pretraining is worth is formed on one kind of card. That file does the work, unchanged; new here
are the paths of the other site, full-precision products on this card, the list of runs, and the second read.

    train   --net N --start S --lr X --seed S --expect-gpu A100      (--smoke gpu: 2 x 2 steps)
    cost    --net N --expect-gpu A100
    start                                   CPU  the first weights of the four arms at seeds 42 and 43, as hashes; TerraMind-B's against the stored runs'
    arm     --net N --start S               the arm's next run, or its choice
    predict --run R --save score|loss --expect-gpu A100
    count   --who R@score|loss              CPU
    gate                                    CPU  L1-L2; writes gate.json beside the first part's
    read                                    CPU  the second part; the repeats' own answer to the first part stands in the first part's sentence
    read --first                            CPU  only if the TITAN V was late: the first part, all on A100s (O's whole search there, N's repeats)
Folders: TMFT_SAME_OUT holds the A100 runs. TMFT_SITE, set on the cluster only, holds what is copied there: hf/, recorded/42.json and 43.json.
TMFT_DATA there holds mm5b/tok, TMFT_BASE_WEIGHTS our base.
L1 the site's switches: every fixed path the training needs is replaced, and products run in full precision (control: without the switch)
L3 test maps: a network's runs are let through whatever the other network's state (no rate yet; our search here and unfinished); another rate's
   run and a missing one are not (control: the answers change once our rate is here)
L2 the second read's sentences on planted numbers, with and without the repeats, and the first part's sentence with a second card that agrees
   and one that does not (control: another case's do not match)
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

SITE = os.environ.get("TMFT_SITE")
_B = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
os.environ.setdefault("TMFT_SAME_OUT", str(_B / "same" / "a100"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                                    # noqa: E402
import terramind_ft_same as S                                                         # noqa: E402

CODE = hashlib.sha256(Path(__file__).read_bytes() + S.CODE.encode()).hexdigest()
FIRST = S.BASE / "same"                                                               # the first part's folder
N_RATE = 2e-5


def here() -> None:
    """The cluster's folders, and no reduced-precision products or convolutions on this card."""
    import torch
    import consistency_step6_pix as PX
    import terramind_ft as TF
    if SITE:
        PX.ROOT5 = Path(os.environ["TMFT_DATA"])
        PX.TOK = PX.ROOT5 / "mm5b" / "tok"
        TF.RECORDED = {s: Path(SITE) / "recorded" / f"{s}.json" for s in (42, 43)}
        S.N6 = Path(os.environ["TMFT_BASE_WEIGHTS"])
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def our_rate() -> float:
    """The first part's chosen rate for our pretrained decoder, written down when that part is finished. With O_HERE its whole search ran here."""
    if (S.OUT / "O_HERE").exists():
        return float(S.chosen("ours", "pretrained")[0].split("_lr")[1].split("_s")[0])          # stops while that search is unfinished
    if not (S.OUT / "our_rate.json").exists():
        raise SystemExit("our pretrained decoder's rate is not here yet")
    return float(json.loads((S.OUT / "our_rate.json").read_text())["rate"])


def repeats(net: str) -> list:
    """One network's pretrained runs on this card. The other network's state is never asked for."""
    if net == "ours" and (S.OUT / "O_HERE").exists():
        return S.chosen("ours", "pretrained")
    return [f"{net}_pretrained_lr{N_RATE if net == 'terramind' else our_rate():g}_s{s}" for s in (42, 43)]


def allowed(run: str) -> bool:
    """Test maps: the chosen runs of the run's own network and start, once finished."""
    net, start = run.split("_")[:2]
    return (S.OUT / "runs" / run / "done.json").exists() and run in (S.chosen(net, "random") if start == "random" else repeats(net))


def gated() -> None:
    g = json.loads((S.OUT / "gate_lts4.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the gate has not passed on this version")
    S.gated()                                                                         # and the first file's own seven checks


def cmd_train(a) -> int:
    here()
    if not a.smoke:
        gated()
        if a.start == "pretrained" and not (a.net == "ours" and (S.OUT / "O_HERE").exists()) and (a.lr != (N_RATE if a.net == "terramind" else our_rate()) or a.seed == 44):
            raise SystemExit("a repeat runs at its chosen rate, seeds 42 and 43")
    a.die_after = 0
    return S.cmd_train(a)


STORED_START = {42: "bc04b5e84f1ba2580cb75f2a5e51facbac4e1ce2842838e63a3e67e2d8a19761", 43: "e70e6f9b6228e46a3d90b600ae694388935a8244f1954e9632cf91866caf1a51"}


def cmd_start(a) -> int:
    """A start may differ between sites (another processor, another library). Compared before any hour is spent."""
    here()
    import terramind_ft as TF
    plain, out = TF.build, {}
    for net in ("terramind", "ours"):
        for start in ("pretrained", "random"):
            for seed in (42, 43):
                TF.build = plain
                out[f"{net} {start} {seed}"] = TF.PX.net_hash(S.swap(net, start).build("tokens", "upernet", (1, 2, 3), seed))
    ok = all(out[f"terramind pretrained {s}"] == h for s, h in STORED_START.items())
    ctrl = all(out[f"terramind random {s}"] != h for s, h in STORED_START.items()) and len(set(out.values())) == 8
    TF.put(S.OUT / f"start_{'lts4' if SITE else 'workstation'}.json", {"when": TF.now(), "ok": ok, "ctrl": ctrl, "sha256": out})
    print(json.dumps({"ok": ok, "ctrl": ctrl, "sha256": out}, indent=1))
    return 0 if ok and ctrl else 1


def cmd_arm(a) -> int:
    return S.cmd_next(a)


def cmd_cost(a) -> int:
    here()
    return S.cmd_cost(a)


def cmd_predict(a) -> int:
    here()
    gated()
    if not allowed(a.run):
        raise SystemExit("test maps are written for the chosen runs of a finished arm only")
    d = json.loads((S.OUT / "runs" / a.run / "done.json").read_text())["cfg"]
    S.swap(d["net"], d["start"])
    import torch
    import terramind_ft_read as RD
    build = RD.TF.build

    def full(*x, **k):                                                                # importing terratorch lowers the precision
        m = build(*x, **k)
        torch.set_float32_matmul_precision("highest")
        return m
    RD.TF.build = full
    return RD.cmd_predict(argparse.Namespace(run=a.run, split="test", save=a.save, draws=False, limit=0, expect_gpu=a.expect_gpu))


# ------------------------------------------------------------------------------------------------------- the read
CARD = "; the change of card is not ruled out as part of the difference"
CROSS = {"both": " (pretrained runs on the TITAN V, random starts on A100s)", "ours": " (our pretrained runs on the TITAN V, all other runs on A100s)"}
ONE = ("the two networks", "our way of training and writing", "levels fit the tree, TerraMind-B against ours", "levels fit the tree, ours in this recipe against our separate maps")
PART = ("TerraMind-B's pretraining", "Our pretraining", "which pretraining is worth more")
PAIRS = ("TerraMind-B minus ours, one recipe", "ours in this recipe minus our way")


def second(m: dict, RD, missing: str = None, moved: bool = False) -> dict:
    """The second part's words and differences at one save. `missing`: whose repeats are missing (None, "ours" or "both"), so whose pretrained runs
    come from the TITAN V. A sentence that crosses cards names both. `moved`: the repeated run left N's own seed gap."""
    r = S.one_save(m, RD)
    crossing = {None: (), "ours": PART[1:], "both": PART}[missing]
    return {"differences": r["differences"], "words": {k: r["words"][k] + (CROSS[missing] + (CARD if moved else "") if k in crossing else "") for k in PART}}


def two_cards(first: str, again: str) -> str:
    """The first part's sentence is never quoted without the other card's answer where that differs."""
    return first if first == again else f"On the TITAN V: {first} | Trained again on A100s: {again}"


def cmd_read(a) -> int:
    gated()
    if a.first:
        return first_here()
    import terramind_ft as TF
    import terramind_ft_read as RD
    R = RD.R
    new = {"tm_random": S.chosen("terramind", "random"), "ours_random": S.chosen("ours", "random")}
    here_ = lambda n: (S.OUT / "runs" / n / "done.json").exists()
    N2 = repeats("terramind")
    O2 = repeats("ours") if (S.OUT / "our_rate.json").exists() or (S.OUT / "O_HERE").exists() else []
    missing = "both" if not all(map(here_, N2)) else "ours" if not O2 or not all(map(here_, O2)) else None
    if missing and not a.missing:
        raise SystemExit(f"repeats are missing ({missing}); --missing reads without them")
    if not here_(N2[0]):
        raise SystemExit("TerraMind-B at seed 42 was not repeated on this card: the change of card is not measured")
    both = not missing
    a100 = new | ({"n42": N2[:1]} if missing == "both" else {"tm": N2}) | ({"ours": O2} if both else {})
    old = [S.STORED.format(s) for s in (42, 43, 44)]
    folder = lambda n: S.BASE if n in old or n in RD.OURS else (S.OUT if any(n in v for v in a100.values()) else FIRST)
    done = {n: json.loads((folder(n) / "runs" / n / "done.json").read_text()) for v in a100.values() for n in v}
    ref = {s: json.loads((S.BASE / "runs" / S.STORED.format(s) / "done.json").read_text()) for s in (42, 43, 44)}
    bad = [n for n, d in done.items() if d["views"] != ref[d["cfg"]["seed"]]["views"] or d["code_sha256"] != ref[42]["code_sha256"] or "A100" not in d["gpu"]]
    bad += [n for n in N2 if n in done and done[n]["init_sha256"] != ref[done[n]["cfg"]["seed"]]["init_sha256"]]
    if bad:
        raise SystemExit(f"the read is invalid: other crops, another loop, another card or other first weights: {bad}")
    W = R.boot_weights(RD.SCENES)

    def stats(n: str, save: str, way: str = "alone", where: Path = None) -> dict:
        RD.COUNTS = (where or folder(n)) / "counts"
        return RD.stats(RD.load(n if n in RD.OURS else f"{n}@{save}", way), W)
    res, cross = {}, {}
    for save in ("score", "loss"):
        st = {k: [stats(n, save, where=S.OUT) for n in v] for k, v in a100.items() if k != "n42"}
        wrong = {n: stats(n, save, "wrong", S.OUT)["miou3"][0] / max(st[k][i]["miou3"][0], 1e-9) for k, v in a100.items() if k != "n42" for i, n in enumerate(v)}
        if max(wrong.values()) >= 0.5:
            raise SystemExit(f"the read is invalid: another crop's tokens read too well: {wrong}")
        N = [stats(n, save)["miou3"][0] for n in old]
        again = stats(N2[0], save, where=S.OUT)["miou3"][0]
        cross[save] = {"stored": N[0], "again_on_the_A100": again, "difference": again - N[0], "N_seed_gap": RD.seed_gap(N), "outside": bool(abs(again - N[0]) > RD.seed_gap(N))}
        if missing == "both":
            st["tm"] = [stats(n, save) for n in old]
        if missing:
            st["ours"] = [stats(n, save, where=FIRST) for n in S_first()]
        res[save] = {k: RD.mean(v) for k, v in st.items()} | {"own": RD.mean([stats(o, save) for o in RD.OURS])}
        res[save] = {"m": res[save], "another_crop_share": wrong}
    moved = bool(missing) and any(c["outside"] for c in cross.values())
    out = {save: second(r["m"], RD, missing, moved) | {"seeds": {k: {q: v[q]["seeds"] for q in S.KEYS} for k, v in r["m"].items()}, "another_crop_share": r["another_crop_share"]} for save, r in res.items()}
    words = {k: S.both(x, out["loss"]["words"][k]) for k, x in out["score"]["words"].items()}
    sizes = []
    if both and not (S.OUT / "O_HERE").exists():                                      # else the first part itself was trained here
        first = json.loads((FIRST / "read_first_part.json").read_text())
        said, r = first["words"], {s: S.one_save(q["m"], RD)["words"] for s, q in res.items()}
        sizes = S.beside(first["saves"], PAIRS, " on the TITAN V") + S.beside(out, PAIRS, " on A100s")
        words = {k: two_cards(said[k], S.both(r["score"][k], r["loss"][k])) for k in ONE} | words
    rates = {f"{n}, random": S.decide(S.finished(n, "random"), False) for n in ("terramind", "ours")}
    TF.put(S.OUT / "read_second.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "runs": a100, "words": words, "across_cards": cross, "rates": rates, "saves": out})
    card = "all on A100s" if both else CROSS[missing].strip(" ()") + "; **missing: " + ("both networks' repeats" if missing == "both" else "our repeats") + " on A100s**"
    title = {"tm": "TerraMind-B, pretrained", "ours": "ours, pretrained, this recipe", "own": "ours, our own way (Section 14)", "tm_random": "TerraMind-B, random start", "ours_random": "ours, random start"}
    md = [f"# One recipe, the same tokens, second part: what pretraining is worth ({TF.now()}; {card}; MM-5B's 3,389 test crops)", ""] + [f"- **{k}:** {x}" for k, x in words.items()]
    md += sizes + S.beside(out, tuple(n for n in out["score"]["differences"] if n not in PAIRS))
    md += [f"- *rate, {k}:* {q['choice']:g}, tried {sorted(q['tried'])}, one rate at the second seed" + ("; **still the best at the end of the range**" if q["at_an_end"] else "") for k, q in rates.items()]
    md += [f"- *TerraMind-B, seed 42, trained once on each card, {'best-scoring' if s == 'score' else 'lowest-loss'} save:* L3 {c['stored']:.1f} (TITAN V) and {c['again_on_the_A100']:.1f} (A100); its own seeds differ by {c['N_seed_gap']:.1f} on average" for s, c in cross.items()]
    for save, r in out.items():
        md += ["", f"## {'Best-scoring' if save == 'score' else 'Lowest-loss'} save, seed by seed", "", "| each level alone | L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % |", "|---" * 7 + "|"]
        md += ["| " + title[k] + " | " + " | ".join(" / ".join(f"{z:.{3 if q == 'agree' else 1}f}" for z in s[q]) for q in S.KEYS) + " |" for k, s in r["seeds"].items()]
        for n, x in r["differences"].items():
            md += ["", f"**{n}**: " + "; ".join(f"{q} {c['difference']:+.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}], seed gap {c['largest_seed_gap']:.3f}" for q, c in x.items())]
    if both:
        md += ["", "The first two differences repeat the first part's on this card. The first part's statement keeps the TITAN V's runs; where the repeats say something else, both stand in the sentence above."]
    (S.OUT / "read_second.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def first_here() -> int:
    """The first part, had the TITAN V been late: O's whole search ran here and N was trained again here. The stored N stands beside."""
    import terramind_ft as TF
    import terramind_ft_read as RD
    if not (S.OUT / "O_HERE").exists():
        raise SystemExit("the first part belongs to the TITAN V: no O_HERE")
    rep, W, old, out = {"tm": repeats("terramind"), "ours": repeats("ours")}, RD.R.boot_weights(RD.SCENES), [S.STORED.format(s) for s in (42, 43, 44)], {}
    ref = {s: json.loads((S.BASE / "runs" / S.STORED.format(s) / "done.json").read_text()) for s in (42, 43, 44)}
    for n in sum(rep.values(), []):
        d = json.loads((S.OUT / "runs" / n / "done.json").read_text())
        if d["views"] != ref[d["cfg"]["seed"]]["views"] or d["code_sha256"] != ref[42]["code_sha256"] or "A100" not in d["gpu"] or n in rep["tm"] and d["init_sha256"] != ref[d["cfg"]["seed"]]["init_sha256"]:
            raise SystemExit(f"the read is invalid: other crops, another loop, another card or other first weights: {n}")

    def stats(who: str, folder: Path, way: str = "alone") -> dict:
        RD.COUNTS = folder / "counts"
        return RD.stats(RD.load(who, way), W)
    for save in ("score", "loss"):
        st = {k: [stats(f"{n}@{save}", S.OUT) for n in v] for k, v in rep.items()}
        if any(stats(f"{n}@{save}", S.OUT, "wrong")["miou3"][0] >= 0.5 * st[k][i]["miou3"][0] for k, v in rep.items() for i, n in enumerate(v)):
            raise SystemExit("the read is invalid: another crop's tokens read too well")
        m = {k: RD.mean(v) for k, v in st.items()} | {"own": RD.mean([stats(o, S.BASE) for o in RD.OURS])}
        kept = RD.mean([stats(f"{n}@{save}", S.BASE) for n in old])
        out[save] = S.one_save(m, RD) | {"seeds": {k: {q: v[q]["seeds"] for q in S.KEYS} for k, v in (m | {"stored": kept}).items()}, "with the stored N": S.one_save(m | {"tm": kept}, RD)}
    said = lambda pick: {k: S.both(x, pick(out["loss"])["words"][k]) for k, x in pick(out["score"])["words"].items()}
    words, other = said(lambda r: r), said(lambda r: r["with the stored N"])
    words = {k: stored_too(x, other[k]) for k, x in words.items()}
    q = S.decide(S.finished("ours", "pretrained"), True)
    TF.put(S.OUT / "read_first_part.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "runs": rep, "words": words, "rate": q, "saves": out})
    title = {"tm": "TerraMind-B, trained again on A100s", "ours": "ours, this recipe, on A100s", "own": "ours, our own way (Section 14)", "stored": "TerraMind-B, stored, from the TITAN V"}
    md = [f"# One recipe, the same tokens, first part, all on A100s ({TF.now()}; MM-5B's 3,389 test crops)", ""] + [f"- **{k}:** {x}" for k, x in words.items()] + S.beside(out, PAIRS)
    md += S.beside({s: r["with the stored N"] for s, r in out.items()}, PAIRS[:1], ", TerraMind-B's stored runs")
    md += [f"- *rate, ours, pretrained:* {q['choice']:g}, seeds {q['seeds']}, tried {sorted(q['tried'])}" + ("; **still the best at the end of the range**" if q["at_an_end"] else ""), S.HEAD_TEST]
    for save, r in out.items():
        md += ["", f"## {'Best-scoring' if save == 'score' else 'Lowest-loss'} save, seed by seed", "", "| each level alone | L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % |", "|---" * 7 + "|"]
        md += ["| " + title[k] + " | " + " | ".join(" / ".join(f"{z:.{3 if q == 'agree' else 1}f}" for z in s[q]) for q in S.KEYS) + " |" for k, s in r["seeds"].items()]
    (S.OUT / "read_first_part.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def stored_too(again: str, stored: str) -> str:
    return again if again == stored else f"With TerraMind-B trained again on A100s: {again} | With its stored runs from the TITAN V: {stored}"


def S_first() -> list:
    """The first part's chosen runs of our pretrained decoder."""
    keep, S.OUT = S.OUT, FIRST
    try:
        return S.chosen("ours", "pretrained")
    finally:
        S.OUT = keep


# ---------------------------------------------------------------------------------------------------------- the gate
def l3() -> dict:
    """Which runs may write test maps, on planted folders."""
    import tempfile
    keep, got = S.OUT, {}

    def ask(run: str):
        try:
            return allowed(run)
        except SystemExit:
            return "stops"
    try:
        for case in ("no rate yet", "our search here, unfinished", "rate here"):
            with tempfile.TemporaryDirectory() as t:
                S.OUT = Path(t)
                plant = lambda n, lr, s: ((S.OUT / "runs" / n).mkdir(parents=True), (S.OUT / "runs" / n / "done.json").write_text(json.dumps(
                    {"run": n, "cfg": {"lr": lr, "seed": s, "smoke": None}, "diverged": None, "reread_ok": True, "wrong_image_ok": True, "top_ok": True, "top": 1, "miou": {"1": {"L1": 1, "L2": 1, "L3": 9 if lr == 1e-4 else 1}}})))
                for s in (42, 43):
                    plant(f"terramind_pretrained_lr2e-05_s{s}", 2e-5, s)
                plant("ours_pretrained_lr0.0001_s42", 1e-4, 42)
                for lr, s in ((2e-5, 42), (1e-4, 42), (5e-4, 42), (1e-4, 43)):
                    plant(f"terramind_random_lr{lr:g}_s{s}", lr, s)
                if case == "rate here":
                    (S.OUT / "our_rate.json").write_text('{"rate": 0.0001}')
                if case.startswith("our search"):
                    (S.OUT / "O_HERE").write_text("")
                got[case] = [ask(n) for n in ("terramind_pretrained_lr2e-05_s43", "terramind_random_lr0.0001_s43", "terramind_random_lr2e-05_s42", "ours_pretrained_lr0.0001_s42", "ours_pretrained_lr0.0001_s43")]
    finally:
        S.OUT = keep
    want = {"no rate yet": [True, True, False, "stops", False], "our search here, unfinished": [True, True, False, "stops", False], "rate here": [True, True, False, True, False]}
    return {"ok": got == want, "ctrl": got["no rate yet"] != got["rate here"], "got": got}


def cmd_gate(a) -> int:
    import subprocess
    code = ("import os,sys,json; sys.argv=['x']; sys.path.insert(0,%r); import terramind_ft_same_lts4 as L, torch; %s"
            "import consistency_step6_pix as PX, terramind_ft as TF; from eo.data import mm5b_head_dataset as MH\n"
            "try: root=str(PX.e6_dataset.__globals__['ROOT5'])\nexcept Exception as e: root=str(e)\n"
            "print(json.dumps([str(PX.TOK), root, str(TF.RECORDED[42]), str(L.S.N6), torch.backends.cudnn.allow_tf32, torch.get_float32_matmul_precision()]))")
    env = {**os.environ, "TMFT_SITE": "/site", "TMFT_DATA": "/site/data", "TMFT_BASE_WEIGHTS": "/site/n6", "CUDA_VISIBLE_DEVICES": ""}
    ask = lambda call: json.loads(subprocess.run([sys.executable, "-c", code % (str(Path(__file__).resolve().parent), call)], env=env, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
    on, off = ask("L.here(); "), ask("")
    want = ["/site/data/mm5b/tok", "/site/data", "/site/recorded/42.json", "/site/n6", False, "highest"]
    r = {"L1": {"ok": on == want, "ctrl": all(x != y for x, y in zip(on[:5], off[:5])), "got": on}}
    import terramind_ft_read as RD
    z, n = np.random.default_rng(0), 1000
    e = {k: z.normal(0, 0.8, n) for k in ("tm", "ours", "own", "tm_random", "ours_random")}
    arm = lambda k, l3: {x: {"point": l3, "reps": l3 + e[k], "seeds": [l3 - 0.2, l3 + 0.2]} for x in S.KEYS[:3] + S.KEYS[4:]} | {"agree": {"point": 0.9, "reps": 0.9 + 0.002 * e[k], "seeds": [0.9, 0.9]}}
    play = lambda t, o, t0, o0, *miss: list(second({"tm": arm("tm", t), "ours": arm("ours", o), "own": arm("own", 23.6), "tm_random": arm("tm_random", t0), "ours_random": arm("ours_random", o0)}, RD, *miss)["words"].values())
    got = {"worst for us": play(34, 24, 22, 24), "both help": play(34, 30, 24, 20), "no repeats, moved": play(34, 30, 24, 20, "both", True),
           "no repeats, not moved": play(34, 30, 24, 20, "both", False), "ours missing": play(34, 30, 24, 20, "ours", False)}
    T, O = "TerraMind-B's", "Our"
    want = {"worst for us": [S.WORTH["higher"].format(T), S.WORTH["within the bar"].format(O), S.MORE["higher"]],
            "both help": [S.WORTH["higher"].format(T), S.WORTH["higher"].format(O), S.MORE["not found"]]}     # four arms with a spread of 0.8 each: an interval of 3.1 either way
    want["no repeats, moved"], want["no repeats, not moved"] = [x + CROSS["both"] + CARD for x in want["both help"]], [x + CROSS["both"] for x in want["both help"]]
    want["ours missing"] = [want["both help"][0]] + [x + CROSS["ours"] for x in want["both help"][1:]]
    got["two cards"] = [two_cards("a", "a"), two_cards("a", "b"), stored_too("a", "a"), stored_too("a", "b")]
    want["two cards"] = ["a", "On the TITAN V: a | Trained again on A100s: b", "a", "With TerraMind-B trained again on A100s: a | With its stored runs from the TITAN V: b"]
    r["L2"] = {"ok": got == want, "ctrl": got["worst for us"] != want["both help"] and got["no repeats, not moved"] != want["both help"], "got": got}
    r["L3"] = l3()
    ok = all(q["ok"] and q["ctrl"] for q in r.values())
    import terramind_ft as TF
    S.OUT.mkdir(parents=True, exist_ok=True)
    TF.put(S.OUT / "gate_lts4.json", {"when": TF.now(), "ok": ok, "code_sha256": CODE, **r})
    print(json.dumps(r, indent=1), "\ngate", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("train", "cost", "start", "arm", "predict", "count", "gate", "read")}
    for n in ("train", "cost", "arm"):
        p[n].add_argument("--net", choices=("ours", "terramind"), required=True)
        p[n].add_argument("--start", choices=("pretrained", "random"), required=True)
    for n in ("train", "cost", "predict"):
        p[n].add_argument("--expect-gpu", required=True)
    p["train"].add_argument("--lr", type=float, required=True)
    p["train"].add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    p["train"].add_argument("--smoke", choices=("cpu", "gpu"))
    p["predict"].add_argument("--run", required=True)
    p["predict"].add_argument("--save", choices=("score", "loss"), required=True)
    p["count"].add_argument("--who", required=True)
    p["read"].add_argument("--missing", action="store_true", help="read although repeats are missing; the sentences that then cross cards name both")
    p["read"].add_argument("--first", action="store_true", help="the first part, all on A100s; only with O_HERE")
    a = ap.parse_args()
    return {"train": cmd_train, "cost": cmd_cost, "start": cmd_start, "arm": cmd_arm, "predict": cmd_predict, "count": S.cmd_count, "gate": cmd_gate, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
