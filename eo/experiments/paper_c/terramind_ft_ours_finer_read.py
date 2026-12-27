#!/usr/bin/env python
"""Paper C: the read of terramind_ft_ours_finer.py's runs, by the rule written before that code (plan, Section 26). CPU, `mor` env.

    count  [--with-or]                   every run's counts from its test maps, and the pixels that contradict the tree where L3 is wrong
    read   [--with-or] [--nf-missing]    the sentences, once; without --with-or it also writes whether the longer input without finer tokens (OR) runs
    test                                 F8: every sentence on planted numbers, on both sides of every limit
    --stand-in: a rehearsal with stored runs in place of the new ones; it writes to the folder that TMFT_SAME_OUT names

OF - O is what the finer tokens give our network, NF - OF sets the two networks side by side with finer tokens. The best-scoring save gives each statement; where the
lowest-loss save says something else, both stand in one sentence. Accuracy and agreement with the tree are read at the same rank, and one sentence says both together.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np                                                                    # noqa: E402
import terramind_ft_ours_finer as F                                                   # noqa: E402

S = F.S
CODE = hashlib.sha256(Path(__file__).read_bytes() + F.CODE.encode()).hexdigest()
BAR, SAVES, SEEDS = S.BAR, ("score", "loss"), (42, 43)
SAVE = {"score": "best-scoring", "loss": "lowest-loss"}
O_AT = S.BASE / "same" / "a100"
O_RUN, NF_OLD, T_OLD, N_OLD = "ours_pretrained_lr0.0001_s{}", F.NAMES["NF"], "mm5b_rebuilt_all_upernet_lr0.0001_fixed_s{}", S.STORED
FAIL = "the read is invalid: "


# -------------------------------------------------------------------------------------------------------- the words
LONGER = " (its input is also longer; that is not separated)"
GAIN = {"higher": "Trained the way TerraMind was, our network too scores higher at L3 with finer tokens",
        "lower": "Trained the way TerraMind was, our network scores lower at L3 with finer tokens, and we do not know why",
        "none": "Trained the way TerraMind was, we did not find that finer tokens, given before the normal block whose features are read, help our network at L3; a gain of 3 points or more is {}ruled out over these test scenes"}
NETS = {"higher": "With finer tokens TerraMind-B, reading the image rebuilt from them, scores higher at L3 than our network reading the tokens themselves",
        "lower": "With finer tokens our network, reading the tokens themselves, scores higher at L3 than TerraMind-B reading the image rebuilt from them",
        "within the bar": "With finer tokens the two networks score within 3 points of each other at L3, TerraMind-B reading the image rebuilt from them and our network the tokens themselves",
        "not found": "With finer tokens we did not find a difference between the two networks at L3, TerraMind-B reading the image rebuilt from them and our network the tokens themselves, and one of 3 points or more is not ruled out"}
IMAGE = "On the normal tokens TerraMind-B read the rebuilt image {:.1f} points lower than the tokens themselves ({:.1f} against {:.1f}), so the image may cost it something here too"
CROSS = " (TerraMind-B on the TITAN V, ours on A100s)"
E4 = "Our own decoder gained 0.6 points from the same tokens. That test differed in our way of training and writing, in seeing a quarter of the crop, and in the map's scale. The smaller view did not explain it for a U-Net; the other two are not separated"
OFF = "no finding (the interval is off 0, but within a seed gap)"
LESS = {"OF - O": {"fewer": "Where L3 is wrong, our network's levels contradict each other less with finer tokens", "more": "Where L3 is wrong, our network's levels contradict each other more with finer tokens",
                   "no difference found": "Where L3 is wrong, we found no difference between finer and normal tokens in how often our network's levels contradict each other", OFF: f"Contradictions where L3 is wrong, our network with finer against normal tokens: {OFF}"},
        "NF - OF": {"fewer": "Where L3 is wrong and both networks have finer tokens, TerraMind-B's levels contradict each other less than ours", "more": "Where L3 is wrong and both networks have finer tokens, TerraMind-B's levels contradict each other more than ours",
                    "no difference found": "Where L3 is wrong and both networks have finer tokens, we found no difference in how often their levels contradict each other", OFF: f"Contradictions where L3 is wrong, TerraMind-B against ours, both with finer tokens: {OFF}"}}
WHO = {"OF - O": ("With finer tokens our network", "its three levels", "with normal ones"), "NF - OF": ("With finer tokens TerraMind-B", "its three levels", "our network")}
SCORES = {"higher": "scores higher at L3 than {}", "lower": "scores lower at L3 than {}", "short": "is not shown to score otherwise at L3 than {} by the bar of 3 points and a seed gap"}
FITS = {"more consistent": "fit the tree better", "less consistent": "fit the tree less well", "as consistent": "fit the tree about as well (within 0.02)",
        "at least as consistent": "fit the tree at least as well", "not settled": "are not shown to fit the tree better or worse"}


def cut(text: str, short: str) -> str:
    return text + (f", but {short}" if short else "")


def points(c: dict) -> str:
    return f"{c['difference']:.1f} [{c['ci'][0]:.1f}, {c['ci'][1]:.1f}]"


def used(costs: list) -> tuple:
    """costs: per seed, L3 on the selection crops as trained minus with another crop's finer blocks. (Does it use them, the words for it.)"""
    m = float(np.mean(costs))
    seeds = "seed by seed " + " and ".join(f"{x:.1f}" for x in costs)
    return m >= BAR, f"{m:.1f} points lower at L3 on the selection crops ({seeds})"


def use_words(c: dict, costs: list) -> str:
    yes, size = used(costs)
    if yes:
        return f"The network does use the finer tokens: with another crop's in their place it reads {size}"
    if c["ci"][0] > 0:
        return f"The gain is not credited to the finer tokens: with another crop's in their place the network reads only {size}"
    if c["ci"][1] < 0:
        return f"The network hardly uses the finer tokens: with another crop's in their place it reads only {size}"
    return f"This comes from a network that does not use the finer tokens: with another crop's in their place it reads only {size}"


def clears(c: dict) -> bool:
    return S.size(c) in ("higher", "lower")


def split(whole: dict, longer: dict, finer: dict) -> str:
    """Of OF - O, the part with the longer input alone and the part with the finer tokens. `whole` clears the bar."""
    each = lambda x: f"{x['difference']:.1f} [{x['ci'][0]:.1f}, {x['ci'][1]:.1f}]"
    if min(longer["difference"], finer["difference"]) >= 0:
        head = f"Of the {whole['difference']:.1f} points, {each(longer)} come with the longer input alone and {each(finer)} with the finer tokens"
    else:
        head = f"The {whole['difference']:.1f} points are the sum of {each(longer)} with the longer input alone and {each(finer)} with the finer tokens"
    a, b = S.size(longer), S.size(finer)
    say = {("higher", "higher"): "both clear the bar", ("higher", None): "only the longer input clears the bar", (None, "higher"): "only the finer tokens clear the bar", (None, None): "neither alone is shown",
           ("lower", "higher"): "both clear the bar, the longer input as a cost", ("higher", "lower"): "both clear the bar, the finer tokens as a cost", ("lower", None): "only the cost of the longer input clears the bar",
           (None, "lower"): "only the cost of the finer tokens clears the bar", ("lower", "lower"): "both clear the bar, as costs"}
    known = lambda w: w if w in ("higher", "lower") else None
    return head + ": " + say[known(a), known(b)]


def gain(c: dict, costs: list, longer: dict | None = None, finer: dict | None = None) -> str:
    """OF - O at L3, one save. longer = OR - O and finer = OF - OR, once OR has run."""
    (lo, hi), w = c["ci"], S.size(c)
    head, _, short = w.partition(", but ")
    if lo <= 0 <= hi:
        apart = any(max(x) - min(x) >= BAR for x in c["seeds"])
        text = GAIN["none"].format("" if hi < BAR and not apart else "not ")
    else:
        text = cut(GAIN[head], short)
    if longer and w == "higher":
        text += ". " + split(c, longer, finer)
    else:
        text += LONGER
    return text + ". " + use_words(c, costs) + (". " + E4 if w == "higher" else "")


def nets(c: dict, image: str, titan: bool = False) -> str:
    """NF - OF at L3, one save."""
    head, _, short = S.size(c).partition(", but ")
    text = cut(NETS[head], short) + (CROSS if titan else "")
    return text + (". " + image if head == "lower" else "")


def contradict(pair: str, c: dict, wrong: tuple, AW, titan: bool = False) -> str:
    return LESS[pair][AW.word(c)] + AW.noted(c, wrong) + (CROSS if titan and pair == "NF - OF" else "")


def together(pair: str, c3: dict, agree: dict, RD, titan: bool = False) -> str:
    """Accuracy and agreement with the tree in one sentence, at the same rank."""
    first, levels, other = WHO[pair]
    acc, fit = S.size(c3) if clears(c3) else "short", S.fits_tree(agree, RD)
    up = {"higher": 1, "lower": -1, "short": 0}[acc], {"more consistent": 1, "less consistent": -1}.get(fit, 0)
    return f"{first} {SCORES[acc].format(other)}, {'and' if up[0] == up[1] else 'while'} {levels} {FITS[fit]}" + (CROSS if titan and pair == "NF - OF" else "")


def one_save(D: dict, costs: list, image: str, con: dict, RD, AW, titan: bool = False) -> dict:
    """D: pair -> measure -> compare's difference; con: pair -> (difference, wrong pixels). The words at one save."""
    a, b = D["OF - O"], D["NF - OF"]
    more = {"longer": D["OR - O"]["miou3"], "finer": D["OF - OR"]["miou3"]} if "OR - O" in D else {}
    w = {"what finer tokens give our network": gain(a["miou3"], costs, **more), "the two networks with finer tokens": nets(b["miou3"], image, titan)}
    for p, title in (("OF - O", "finer against normal tokens"), ("NF - OF", "TerraMind-B against ours, both finer")):
        w[f"accuracy and consistency, {title}"] = together(p, D[p]["miou3"], D[p]["agree"], RD, titan)
        w[f"contradictions where L3 is wrong, {title}"] = contradict(p, *con[p], AW, titan)
    return w


# --------------------------------------------------------------------------------------------------- counts and read
def arms(with_or: bool, nf_missing: bool, stand_in: bool = False) -> dict:
    """arm -> (its runs, the folder they lie in)."""
    if stand_in:                                                                      # stored runs of other arms in the new ones' place, all in the first folder
        old = lambda n: ([n.format(s) for s in SEEDS], S.BASE)
        return {"O": ([O_RUN.format(s) for s in SEEDS], O_AT), "OF": old(NF_OLD), "NF": old("mm5b_pixels_all_upernet_lr0.0001_fixed_s{}")} | ({"OR": old(T_OLD)} if with_or else {})
    return {"O": ([O_RUN.format(s) for s in SEEDS], O_AT), "OF": (F.runs("OF"), S.OUT), "NF": ([NF_OLD.format(s) for s in (42, 43, 44)], S.BASE) if nf_missing else (F.runs("NF"), S.OUT)} \
        | ({"OR": (F.runs("OR"), S.OUT)} if with_or else {})


def cmd_count(a) -> int:
    """The reader's own counts, and per scene (wrong pixels, contradicting among them, L3 wrong, contradicting among those) of every run's two seeds."""
    import terramind_ft_among_wrong as AW
    R, v = AW.R, AW.R.test_views()
    scene, names = R.scene_index(v, np.arange(len(v)))
    truth, out = np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r"), S.OUT / "among_wrong"
    out.mkdir(parents=True, exist_ok=True)
    for arm, (runs, folder) in arms(a.with_or, a.nf_missing, a.stand_in).items():
        for n in runs:
            for sv in SAVES:
                if folder == S.OUT:
                    S.cmd_count(argparse.Namespace(who=f"{n}@{sv}"))
                f = out / f"{arm}__{n}@{sv}.npz"
                if f.exists() and str(np.load(f)["code"]) == AW.CODE or int(n[-2:]) not in SEEDS:
                    continue
                m, z = AW.at(folder, AW.RD.ways, f"{n}@{sv}")["alone"], np.zeros((len(names), 4))
                for i in range(len(v)):
                    x = AW.masks(m(i), np.asarray(truth[i]))
                    z[scene[i]] += (x[0].sum(), (x[0] & x[1]).sum(), x[2].sum(), (x[2] & x[1]).sum())
                np.savez(f, code=AW.CODE, z=z)
                print(f"{arm} {n} {sv}: {100 * z[:, 3].sum() / z[:, 2].sum():.1f}% contradict the tree where L3 is wrong", flush=True)
    return 0


def checked(A: dict, stand_in: bool) -> dict:
    """Every run finished on an A100, from the code and first weights and with the crops that the rule names. Returns what the record keeps of them."""
    done = {(k, n): json.loads((f / "runs" / n / "done.json").read_text()) for k, (ns, f) in A.items() for n in ns}
    views = {s: json.loads((O_AT / "runs" / O_RUN.format(s) / "done.json").read_text())["views"] for s in SEEDS}
    views[44] = json.loads((S.BASE / "runs" / N_OLD.format(44) / "done.json").read_text())["views"]
    bad = [n for (k, n), d in done.items() if d["views"] != views[d["cfg"]["seed"]] or d["diverged"] or not (d["wrong_image_ok"] and d["reread_ok"] and d["top_ok"])]
    if views[42] == views[43]:
        raise SystemExit(FAIL + "the two seeds saw the same crops")
    if not stand_in:
        import terramind_ft_finer as FN
        bad += [n for (k, n), d in done.items() if k in ("OF", "OR") and (d["cfg"].get("blocks"), d["cfg"].get("added_by")) != (k, F.CODE)]
        bad += [n for (k, n), d in done.items() if k == "NF" and d["cfg"].get("added_by") != FN.CODE]
        bad += [n for (k, n), d in done.items() if A[k][1] != S.BASE and "A100" not in d["gpu"]]
        bad += [n for (k, n), d in done.items() if k in ("OF", "OR") and d["cfg"]["seed"] in SEEDS and not d["init_sha256"].startswith(F.O_START[d["cfg"]["seed"]])]
        bad += [n for (k, n), d in done.items() if k == "NF" and d["cfg"]["seed"] in SEEDS and not d["init_sha256"].startswith(F.NF_START[d["cfg"]["seed"]])]
    if bad:
        raise SystemExit(FAIL + f"other crops, first weights, code or card, or a failed control: {sorted(set(bad))}")
    return {f"{k} {n}": {"gpu": d["gpu"], "best-scoring epoch": d["top"], "lowest-loss epoch": d["best"]["epoch"], "training loss, last epoch": d["train_loss"][str(d["epoch"])], "hours": round(d["seconds"] / 3600, 2)} for (k, n), d in done.items()}


def costs_of(runs: list, stand_in: bool) -> tuple:
    """Per seed: L3 on the selection crops as trained minus with another crop's finer blocks; and beside it, with another crop's normal block."""
    if stand_in:
        return [5.0, 4.0], {"stand-in": "planted"}
    use = {n: json.loads((S.OUT / "use" / f"{n}.json").read_text()) for n in runs}
    for n, u in use.items():
        d = json.loads((S.OUT / "runs" / n / "done.json").read_text())
        if u["code_sha256"] != F.CODE or u["epoch"] != d["top"] or max(abs(u["as trained"][k] - v) for k, v in d["miou"][str(d["top"])].items()) >= 0.1:
            raise SystemExit(FAIL + f"{n}: the check of what it uses does not read its stored score again")
    return [u["as trained"]["L3"] - u["another crop's finer blocks"]["L3"] for u in use.values()], use


def cmd_read(a) -> int:
    import terramind_ft as TF
    import terramind_ft_among_wrong as AW
    import terramind_ft_read as RD
    if not a.stand_in:
        F.gated()
        g = json.loads((S.OUT / "gate_read.json").read_text())
        if not (g["ok"] and g["code_sha256"] == CODE):
            raise SystemExit("the sentences have not been tried on this version")
    if a.with_or and not a.stand_in and not F.or_allowed():
        raise SystemExit("OF's read did not ask for OR")
    A = arms(a.with_or, a.nf_missing, a.stand_in)
    seen, W = checked(A, a.stand_in), RD.R.boot_weights(RD.SCENES)

    def stats(n: str, sv: str, folder: Path, way: str = "alone") -> dict:
        RD.COUNTS = folder / "counts"
        return RD.stats(RD.load(f"{n}@{sv}", way), W)
    pairs = {"OF - O": ("OF", "O"), "NF - OF": ("NF", "OF")} | ({"OR - O": ("OR", "O"), "OF - OR": ("OF", "OR")} if a.with_or else {})
    costs, use = costs_of(A["OF"][0], a.stand_in)
    old = {k: [stats(n.format(s), "score", S.BASE)["miou3"][0] for s in (42, 43, 44)] for k, n in (("T", T_OLD), ("N", N_OLD))}
    t, n0 = (float(np.mean(old[k])) for k in ("T", "N"))
    if (round(t, 1), round(n0, 1)) != (32.4, 34.3):
        raise SystemExit(FAIL + f"TerraMind-B on the normal tokens does not read as stored: {t:.2f}, {n0:.2f}")
    image, out = IMAGE.format(n0 - t, t, n0), {}

    def contradictions(first: str, second: str, sv: str) -> tuple:
        z = {k: [np.load(S.OUT / "among_wrong" / f"{k}__{n}@{sv}.npz") for n in A[k][0] if int(n[-2:]) in SEEDS] for k in (first, second)}
        if any(str(q["code"]) != AW.CODE for x in z.values() for q in x):
            raise SystemExit(FAIL + "contradictions counted by another version")
        one = lambda q: {"x": (100 * q[:, 3].sum() / q[:, 2].sum(), 100 * (W @ q[:, 3]) / (W @ q[:, 2]))}
        m = {k: RD.mean([one(q["z"]) for q in x]) for k, x in z.items()}
        return RD.compare(m[first], m[second], "x"), tuple(float(np.mean([q["z"][:, 0].sum() for q in z[k]])) for k in (first, second))
    for sv in SAVES:
        st = {k: [stats(n, sv, f) for n in ns] for k, (ns, f) in A.items()}
        wrong = {n: stats(n, sv, f, "wrong")["miou3"][0] / max(x["miou3"][0], 1e-9) for k, (ns, f) in A.items() for n, x in zip(ns, st[k])}
        if max(wrong.values()) >= 0.5:
            raise SystemExit(FAIL + f"another crop's input reads too well: {wrong}")
        m = {k: RD.mean(v) for k, v in st.items()}
        D = {p: {q: RD.compare(m[x], m[y], q) for q in S.KEYS} for p, (x, y) in pairs.items()}
        con = {p: contradictions(*pairs[p], sv) for p in ("OF - O", "NF - OF")}
        old_nf, old_t = (RD.mean([stats(x.format(s), sv, S.BASE) for s in (42, 43, 44)]) for x in (NF_OLD, T_OLD))
        beside = {"NF on the TITAN V, three seeds, minus OF": {q: RD.compare(old_nf, m["OF"], q) for q in S.KEYS}, "TerraMind-B's own gain, finer image minus normal image, TITAN V": {q: RD.compare(old_nf, old_t, q) for q in S.KEYS}}
        out[sv] = {"words": one_save(D, costs, image, con, RD, AW, a.nf_missing), "differences": D | beside, "contradictions": {p: x[0] for p, x in con.items()}, "another_crop_share": wrong,
                   "seeds": {k: {q: v[q]["seeds"] for q in S.KEYS} for k, v in (m | {"NF, TITAN V": old_nf}).items()},
                   "free": {w: {k: {q: x["seeds"] for q, x in RD.mean([stats(n, sv, f, w) for n in ns]).items() if q in S.KEYS} for k, (ns, f) in A.items()} for w in ("tree", "path")}}
    words = {k: S.both(x, out["loss"]["words"][k]) for k, x in out["score"]["words"].items()}
    if len(A["OF"][0]) > 2:
        words["seeds"] = "The scores of our network with finer tokens use three seeds, the contradictions two (42 and 43)"
    first = S.size(out["score"]["differences"]["OF - O"]["miou3"]) == "higher"
    name = "read" if a.with_or else "read_first"
    if (S.OUT / f"{name}.json").exists() and not a.stand_in:
        raise SystemExit("this read has been done: its numbers stand")
    TF.put(S.OUT / f"{name}.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "runs": {k: ns for k, (ns, _) in A.items()}, "trained": seen, "words": words, "OR_runs": first, "use": use, "costs": costs, "saves": out, "stand_in": a.stand_in})
    title = {"O": "O, our network, normal tokens", "OF": "OF, our network, finer tokens", "OR": "OR, our network, the longer input alone", "NF": "NF, TerraMind-B, finer tokens' image", "NF, TITAN V": "NF, trained on the TITAN V, three seeds"}
    md = [f"# Our network with finer tokens ({TF.now()}; MM-5B's 3,389 test crops, a further look at them)", ""] + [f"- **{k}:** {x}" for k, x in words.items()]
    md += [f"- *the longer input without finer tokens (OR):* {'runs next, OF - O clears the bar' if first else 'does not run, OF - O does not clear the bar'}"] if not a.with_or else []
    md += S.beside(out, tuple(out["score"]["differences"]))
    md += [f"- *contradictions where L3 is wrong, {p}, {SAVE[sv]} save:* {AW.size(out[sv]['contradictions'][p])}" for p in ("OF - O", "NF - OF") for sv in SAVES]
    md += [f"- *with another crop's normal block behind its own finer blocks, {n}, selection crops:* L3 {u['another crop' + chr(39) + 's normal block']['L3']:.1f} against {u['as trained']['L3']:.1f}" for n, u in use.items() if not a.stand_in]
    md += ["- *not separated:* detail and a cleaner picture; the finer tokens come beside the normal ones for ours and in their place for TerraMind-B; both rates were searched on normal tokens"]
    row = lambda s: " | ".join(" / ".join(f"{z:.{3 if k == 'agree' else 1}f}" for z in s[k]) for k in S.KEYS)
    for sv, r in out.items():
        md += ["", f"## {SAVE[sv].capitalize()} save, seed by seed", "", "| | L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % |", "|---" * 7 + "|"]
        md += [f"| {title[k]} | {row(s)} |" for k, s in r["seeds"].items()] + [f"| {title[k]}, {'parents from the tree' if w == 'tree' else 'best path'} | {row(s)} |" for w, x in r["free"].items() for k, s in x.items()]
        for p, x in r["differences"].items():
            md += ["", f"**{p}**: " + "; ".join(f"{k} {c['difference']:+.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}], seed gap {c['largest_seed_gap']:.3f}" for k, c in x.items())]
    (S.OUT / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# ----------------------------------------------------------------------------------------------------------- the test
def cmd_test(a) -> int:
    import terramind_ft_among_wrong as AW
    import terramind_ft_read as RD

    def c(d, lo, hi, seeds=((30.0, 31.0), (30.0, 31.0))):
        gap = max(RD.seed_gap(list(x)) for x in seeds)
        return {"terramind": 30.0 + d, "ours": 30.0, "seeds": [list(x) for x in seeds], "difference": d, "ci": [lo, hi], "largest_seed_gap": gap, "over_gaps": abs(d) > gap}
    ok, eps, use, idle = {}, 1e-9, [5.0, 4.0], [1.0, 2.0]
    far, wide = ((30.0, 33.0), (30.0, 31.0)), ((30.0, 34.0), (30.0, 31.0))
    none, up, down = GAIN["none"], GAIN["higher"], GAIN["lower"]
    note = lambda t: t.split(", but ")[1].split(": not a finding")[0] if ", but " in t else None
    g = lambda x, u=use, **k: gain(x, u, **k)
    # --- OF - O: every row of the table, both sides of every limit, unrounded
    ok["gain: clears the bar"] = g(c(5, 3.5, 6)).startswith(up + LONGER) and note(g(c(5, 3.5, 6)).split(".")[0]) is None
    ok["gain: 3 points exactly clears, a hair less does not"] = [S.size(c(3.0, 1, 5)), S.size(c(3 - eps, 1, 5))] == ["higher", "higher, but under 3 points: not a finding"]
    ok["gain: at a seed gap exactly it does not clear"] = [S.size(c(4.0, 1, 5, wide)), S.size(c(4 + eps, 1, 5, wide))] == ["higher, but within a seed gap: not a finding", "higher"]
    ok["gain: short of both"] = note(g(c(1, 0.5, 2, ((30.0, 32.0), (30.0, 31.0))))) == "under 3 points and within a seed gap"
    ok["none: a gain of 3 ruled out only below 3"] = [g(c(1, -1, x)).startswith(none.format(y) + LONGER) for x, y in ((3 - eps, ""), (3.0, "not "))] == [True, True]
    ok["none: seeds 3 points apart leave it open"] = [g(c(1, -1, 2, x)).startswith(none.format(y)) for x, y in ((((30.0, 33 - eps), (30.0, 31.0)), ""), (far, "not "), (((30.0, 31.0), (30.0, 33.0)), "not "))] == [True] * 3
    ok["none: three seeds, the outer two count"] = g(c(1, -1, 2, ((30.0, 31.5, 33.0), (30.0, 31.0)))).startswith(none.format("not "))
    ok["none: an end at 0 is still none"] = g(c(1, 0.0, 2)).startswith(none.format("")) and not g(c(1, eps, 2)).startswith(none.format(""))
    ok["lower: with and without its note"] = g(c(-5, -6, -4)).startswith(down + LONGER) and note(g(c(-1.5, -2, -1))) == "under 3 points"
    texts = [g(x) for x in (c(5, 3.5, 6), c(2, 1, 3), c(1, -1, 2), c(1, -1, 4), c(-5, -6, -4), c(-1.5, -2, -1))]
    ok["every one carries the bracket on the longer input"] = all(LONGER in t for t in texts) and len(set(texts)) == 6
    ok["our earlier test is named only where the bar is cleared"] = [E4 in t for t in texts] == [True] + [False] * 5
    # --- does it use the finer tokens
    ok["use: 3 points exactly is use, a hair less is not"] = [used([3.0, 3.0])[0], used([3 - eps, 3 - eps])[0], used([5.0, 1.0])[0], used([5.0, 0.9])[0]] == [True, False, True, False]
    ok["use: no gain is credited, a null is said to come from no use"] = "not credited to the finer tokens" in g(c(5, 3.5, 6), idle) and "comes from a network that does not use" in g(c(1, -1, 2), idle) and "hardly uses" in g(c(-5, -6, -4), idle)
    ok["use: said in every case, with both seeds"] = all("seed by seed 5.0 and 4.0" in t and "does use the finer tokens" in t for t in texts) and "seed by seed 1.0 and 2.0" in g(c(1, -1, 2), idle)
    # --- the split, once OR has run
    s = lambda x, y, t=c(5, 3.5, 6): g(t, longer=x, finer=y)
    small, big, cost = c(0.5, -1, 2), c(4.5, 3, 6), c(-4, -5, -3)
    want = {"both clear the bar": (big, big), "only the longer input clears the bar": (big, small), "only the finer tokens clear the bar": (small, big), "neither alone is shown": (small, small),
            "both clear the bar, the longer input as a cost": (cost, c(9, 8, 10)), "both clear the bar, the finer tokens as a cost": (c(9, 8, 10), cost), "only the cost of the longer input clears the bar": (cost, small), "only the cost of the finer tokens clears the bar": (small, cost)}
    ok["split: every ending from its own numbers"] = all(f": {k}. " in s(*v) for k, v in want.items())
    ok["split: replaces the bracket"] = LONGER not in s(small, big) and "Of the 5.0 points, 0.5 [-1.0, 2.0] come with the longer input alone and 4.5 [3.0, 6.0] with the finer tokens" in s(small, big)
    ok["split: a cost is not said to be a part of the points"] = "are the sum of -4.0 [-5.0, -3.0] with the longer input alone" in s(cost, c(9, 8, 10)) and "Of the" not in s(cost, c(9, 8, 10)).split("are the sum")[0]
    ok["split: only where OF - O clears the bar"] = LONGER in s(small, big, c(2, 1, 3)) and "clear the bar" not in s(small, big, c(2, 1, 3))
    ok["split: a lead short of the bar does not clear it"] = ": neither alone is shown. " in s(c(2.5, 1, 4), c(2.5, 1, 4))
    # --- the two networks
    im = IMAGE.format(1.9, 32.4, 34.3)
    n = lambda x, **k: nets(x, im, **k)
    ok["networks: five cases"] = [n(c(5, 4, 6)), n(c(-5, -6, -4)), n(c(0.5, -1, 2)), n(c(0.5, -1, 4)), n(c(2, 1, 3))] == [NETS["higher"], NETS["lower"] + ". " + im, NETS["within the bar"], NETS["not found"], NETS["higher"] + ", but under 3 points: not a finding"]
    ok["networks: the image is named wherever ours is ahead, nowhere else"] = [im in n(x) for x in (c(-5, -6, -4), c(-2, -3, -1), c(5, 4, 6), c(0.5, -1, 2))] == [True, True, False, False]
    ok["networks: within 3 points only with both ends inside and the seeds close"] = [n(x) == NETS[k] for x, k in ((c(0.5, -1, 3 - eps), "within the bar"), (c(0.5, -1, 3.0), "not found"), (c(-0.5, -3.0, 1), "not found"), (c(0.5, -1, 2, far), "not found"))] == [True] * 4
    ok["networks: the cards are named only where they differ"] = CROSS not in n(c(5, 4, 6)) and n(c(5, 4, 6), titan=True) == NETS["higher"] + CROSS and n(c(-5, -6, -4), titan=True) == NETS["lower"] + CROSS + ". " + im
    # --- accuracy and consistency together
    q = lambda lo, hi, gap=0.001: {"terramind": 0, "ours": 0, "difference": (lo + hi) / 2, "ci": [lo, hi], "largest_seed_gap": gap, "over_gaps": abs(lo + hi) / 2 > gap, "seeds": [[0, 0], [0, 0]]}
    fit = {"more consistent": q(0.021, 0.03), "less consistent": q(-0.03, -0.021), "as consistent": q(-0.01, 0.01), "at least as consistent": q(-0.01, 0.03), "not settled": q(-0.03, 0.03)}
    ok["agreement: the five words"] = {k: S.fits_tree(v, RD) for k, v in fit.items()} == {k: k for k in fit}
    acc = {"higher": c(5, 4, 6), "lower": c(-5, -6, -4), "short": c(2, 1, 3)}
    both_ = {(p, i, j): together(p, x, y, RD) for p in WHO for i, x in acc.items() for j, y in fit.items()}
    ok["together: 30 sentences, all different"] = len(set(both_.values())) == 30
    ok["together: 'and' only where both go one way"] = all((", and " in t) == ({"higher": 1, "lower": -1, "short": 0}[i] == {"more consistent": 1, "less consistent": -1}.get(j, 0)) for (p, i, j), t in both_.items())
    ok["together: no side is claimed that was not read"] = all(("scores higher" in t) == (i == "higher") and ("scores lower" in t) == (i == "lower") and ("tree better," not in t) and ("the tree better" in t.replace("shown to fit the tree better", "")) == (j == "more consistent") for (p, i, j), t in both_.items())
    # --- contradictions where L3 is wrong
    words = {"fewer": c(-9, -11, -7), "more": c(9, 7, 11), "no difference found": c(1, -1, 3), OFF: c(2, 1, 3, ((10.0, 12.5), (10.0, 11.0)))}
    ok["contradictions: every word gives its own sentence"] = all(contradict(p, v, (3, 2), AW).startswith(LESS[p][k]) for p in LESS for k, v in words.items()) and len({t for x in LESS.values() for t in x.values()}) == 8
    ok["contradictions: none claims more than its reading"] = all((" less " in t) == (k == "fewer") and (" more " in t) == (k == "more") for x in LESS.values() for k, t in x.items())
    ok["contradictions: the note on accuracy"] = [AW.NOTE in contradict("NF - OF", x, w, AW) for x, w in ((c(-2, -3, -1), (3, 2)), (c(-2, -3, -1), (2, 3)), (c(-9, -11, -7), (3, 2)))] == [True, False, False]
    # --- a whole save, and both saves in one sentence
    D = lambda x, y: {"OF - O": {"miou3": x, "agree": fit["as consistent"]}, "NF - OF": {"miou3": y, "agree": fit["more consistent"]}}
    con = {p: (words["no difference found"], (3, 2)) for p in WHO}
    w1, w2 = (one_save(D(x, c(5, 4, 6)), use, im, con, RD, AW) for x in (c(5, 3.5, 6), c(1, -1, 2)))
    k0 = "what finer tokens give our network"
    ok["a save: six sentences"] = len(w1) == 6 and all(w1.values())
    ok["both saves in one sentence where they differ"] = " At the lowest-loss save: " in S.both(w1[k0], w2[k0]) and S.both(w1["the two networks with finer tokens"], w2["the two networks with finer tokens"]) == NETS["higher"]
    ok["with the TITAN V's runs the cards are named, but not where only ours are read"] = [CROSS in t for t in one_save(D(c(5, 3.5, 6), c(5, 4, 6)), use, im, con, RD, AW, True).values()] == [False, True, False, False, True, True]

    def true(x, t):
        """A sentence's own conditions, asked of the numbers it was given."""
        (lo, hi), d = x["ci"], x["difference"]
        if t.startswith(none.split("{}")[0]):
            return lo <= 0 <= hi and ("not ruled out" in t) == (hi >= 3 or any(max(q) - min(q) >= 3 for q in x["seeds"]))
        return not lo <= 0 <= hi and t.startswith(up if d > 0 else down) and ("not a finding" in t) == (abs(d) < 3 or abs(d) <= x["largest_seed_gap"])
    y = np.random.default_rng(1)
    draw = [c(d, d - p, d + r, ((30.0, 30.0 + g1), (30.0, 30.0 + g2))) for d, p, r, g1, g2 in zip(y.normal(0, 4, 4000), y.exponential(2.5, 4000), y.exponential(2.5, 4000), y.exponential(1.5, 4000), y.exponential(1.5, 4000))]
    ok["4,000 random intervals, every sentence true"] = all(true(x, g(x)) for x in draw)
    ctrl = {"another case's sentence is refused": not true(c(5, 3.5, 6), g(c(1, -1, 2))) and not true(c(1, -1, 2), g(c(5, 3.5, 6))) and not true(c(1, -1, 4), g(c(1, -1, 2))), "another ending is refused": ": both clear the bar. " not in s(small, big)}
    S.OUT.mkdir(parents=True, exist_ok=True)
    import terramind_ft as TF
    r = {"when": TF.now(), "code_sha256": CODE, "ok": all(ok.values()) and all(ctrl.values()), "checks": ok, "controls": ctrl}
    TF.put(S.OUT / "gate_read.json", r)
    for k, t in (("clears the bar", g(c(5.2, 3.6, 6.9))), ("clears the bar, OR run", s(c(1.1, -0.4, 2.6), c(4.1, 2.9, 5.3), c(5.2, 3.6, 6.9))), ("none", g(c(0.6, -0.8, 2.1))), ("none, not used", g(c(0.6, -0.8, 2.1), idle)), ("ours ahead", n(c(-4.2, -5.6, -2.9)))):
        print(f"\n## {k}\n{t}.")
    print("\n## together\n" + "\n".join(both_[p, "higher", "as consistent"] + "." for p in WHO))
    print(f"\nF8: {len(ok)} checks and {len(ctrl)} controls,", "ALL PASS" if r["ok"] else f"FAILED: {[k for k, v in (ok | ctrl).items() if not v]}")
    return 0 if r["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("count", "read", "test"))
    ap.add_argument("--with-or", action="store_true")
    ap.add_argument("--nf-missing", action="store_true", help="TerraMind-B's repeats on A100s are missing: its three runs from the TITAN V, named in every sentence")
    ap.add_argument("--stand-in", action="store_true")
    a = ap.parse_args()
    return {"count": cmd_count, "read": cmd_read, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
