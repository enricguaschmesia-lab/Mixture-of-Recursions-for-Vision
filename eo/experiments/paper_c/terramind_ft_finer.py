#!/usr/bin/env python
"""Paper C, TerraMind against our decoder, two additions on finer tokens (MM-5B): the training loop, the maps, the counts and the
statistics are terramind_ft.py's and terramind_ft_read.py's, unchanged. Only the image, and for the U-Net the network, differ.

  finer   TerraMind on the image rebuilt from the 2x tokens (OUT)
  unet    the ImageNet U-Net with its own recipe, L3 alone, 25 epochs, on pixels | rebuilt | finer | cleaned (OUT/unet_fixed)

    gate                                       CPU  F1-F4, below
    train   finer|unet --seed S [--image I] --expect-gpu CARD
    cross   unet --expect-gpu CARD             the other card's stored pixel U-Net reads the same here (control: another image's normalisation)
    card                                       CPU  may this card be used? `cross`, and the pixel run repeated here: same start, crops, first epoch
    predict finer|unet --run R --save score|loss --expect-gpu CARD   the test crops; needs the family's GO_TEST
    count   finer|unet --who R@score|loss      CPU
    read    finer|unet                         CPU  the statements fixed beforehand in the plan
F1 the images are the ones the stored U-Nets were trained on (control: another image's statistics)
F2 a view's image is that crop's own, turned to the view (control: the next crop's is not); all sources give the same labels
F3 the U-Net starts from the recorded weights of its seed (control: the other seed's)
F4 every statement comes out of planted numbers, at one save and across the two
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

BASE = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
FAMILY = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] in ("finer", "unet") else None
os.environ["TMFT_OUT"] = str(BASE / "unet_fixed" if FAMILY == "unet" else BASE)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                                    # noqa: E402
import terramind_ft as TF                                                             # noqa: E402
import terramind_ft_read as RD                                                        # noqa: E402

PX, R = TF.PX, RD.R
CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FILES = {"pixels": "P", "rebuilt": "T", "finer": "T2", "cleaned": "T4"}
SEEDS = (42, 43)
OLD = {(k, s): (PX.OUT if s == 42 else PX.OUT / "s43") / f"run_{a}" / "done.json" for k, a in FILES.items() for s in SEEDS}
OTHER_CARD = BASE / "known_fixed" / "runs"                                            # the pixel U-Nets at 25 epochs, TITAN V
UNET = "mm5b_{image}_L3_all_unet_lr0.001_fixed_s{seed}"
TMIND = "mm5b_{image}_all_upernet_lr0.0001_fixed_s{seed}"
BAR, OLD_SHARE = 3.0, {42: (0.45, 0.63), 43: (0.36, 0.55)}                             # each seed's own interval in the accuracy plan, 6.13
FAIL = "the read is invalid: "
FIRST = {}                                                                            # seed -> first_weights
_Data = TF.Data


class Data(_Data):
    """terramind_ft's crops, with the finer and the cleaned image as two more sources."""

    def __init__(self, source: str = "pixels"):
        super().__init__("pixels" if source in ("finer", "cleaned") else source)
        if source in ("finer", "cleaned"):
            self.x, self.source = TF.Rows(PX.CACHE / f"{FILES[source]}.npy"), source


TF.Data = Data                                                                        # terramind_ft_read asks TF for it too


# ------------------------------------------------------------------------------------------------- the ImageNet U-Net
def recorded(image: str, seed: int) -> dict:
    return json.loads(OLD[image, seed].read_text())


def first_weights(seed: int) -> str:
    """The hash that terramind_ft's loop records for the U-Net's first weights. The loop hashes the network inside Known, where every name
    starts with "encoder.", so the same weights give another hash than the stored runs'. Both are taken from the one network built here."""
    m, h = PX.build_net(seed), hashlib.sha256()
    if any(PX.net_hash(m) != recorded(k, seed)["init_sha256"] for k in FILES):
        raise SystemExit(FAIL + f"seed {seed}: not the recorded initial weights")
    for k, v in sorted(m.state_dict().items()):
        h.update(f"encoder.{k}".encode())
        h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()


def same_start(d: dict, init: str, views: dict) -> bool:
    """The run started from these weights and saw these crops, in every epoch that both have."""
    n = set(d["views"]) & set(views)
    return d["init_sha256"] == init and bool(n) and all(d["views"][e] == views[e] for e in n)


def use_unet() -> None:
    """Swap the network, its normalisation and its two learning rates into terramind_ft's loop."""
    import torch
    net, N = {}, {}

    class Known(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.encoder, self.levels = m, torch.nn.ModuleDict({"L3": torch.nn.Identity()})

    class TwoRates(torch.optim.AdamW):
        """The loop sets one rate for all; the encoder's groups take a tenth of it, the U-Net's own recipe."""
        def __init__(self, params, lr, weight_decay):
            enc, dec = ([p for n, p in net["m"].named_parameters() if n.startswith("encoder.") == e] for e in (True, False))
            if {id(p) for p in params} != {id(p) for p in enc + dec}:
                raise SystemExit("the optimiser was given other parameters than the U-Net's")
            super().__init__([{"params": dec, "ratio": 1.0}, {"params": enc, "ratio": PX.LR_ENC / PX.LR_DEC}], lr=lr, weight_decay=weight_decay)

        def step(self, *a, **k):
            for g in self.param_groups:
                g["lr"] *= g["ratio"]
            return super().step(*a, **k)

    def build(source, decoder, levels, seed, pretrained=True):
        net["m"] = PX.build_net(seed)
        if PX.net_hash(net["m"]) != recorded(source, seed)["init_sha256"]:
            raise SystemExit("not the recorded initial weights")
        return Known(net["m"])

    def forward(m, x, source):
        if source not in N:
            s = json.loads((PX.CACHE / f"{FILES[source]}_stats.json").read_text())
            N[source] = [torch.tensor(s[k], dtype=torch.float32, device=x.device).view(1, -1, 1, 1) for k in ("mean", "std")]
        return m.encoder((x.float() - N[source][0]) / N[source][1])
    TF.build, TF.forward, TF.heads, TF.WD = build, forward, (lambda m, f: {"L3": f}), PX.WD
    torch.optim.AdamW = TwoRates
    if (TF.CLIP, TF.E, TF.BATCH, TF.WARM) != (PX.CLIP, PX.E, PX.BATCH, PX.WARM):
        raise SystemExit("the loop and the U-Net's recipe differ")


def keep_last(run: str) -> None:
    """Also store the last epoch's weights (s2_tokenizer_tm.py's way): the loop hashes the encoder once at the start and once after its
    last epoch, and at that second call the network is the last epoch's."""
    import torch
    build, net_hash, K = TF.build, PX.net_hash, {"net": None, "calls": 0}

    def my_build(*a, **k):
        K["net"] = build(*a, **k)
        return K["net"]

    def my_hash(m):
        if K["net"] is not None and m is K["net"].encoder:
            K["calls"] += 1
            if K["calls"] == 2:
                f = TF.RUNS / run / "last_epoch.pt"
                torch.save(K["net"].state_dict(), f.with_suffix(".tmp"))
                os.replace(f.with_suffix(".tmp"), f)
        return net_hash(m)
    TF.build, PX.net_hash = my_build, my_hash


def cmd_train(a) -> int:
    from argparse import Namespace
    g = json.loads((BASE / "finer_gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the gate has not passed on this version")
    unet = a.family == "unet"
    if unet:
        use_unet()
    n = Namespace(cmd="train", way="all", decoder="unet" if unet else "upernet", lr=PX.LR_DEC if unet else 1e-4, schedule="fixed", seed=a.seed,
                  input=a.image if unet else "finer", levels=[3] if unet else [1, 2, 3], smoke=a.smoke, repeat=False, die_after=0,
                  expect_gpu=a.expect_gpu, added_by=CODE)
    if unet:
        return TF.cmd_train(n)
    rd = TF.RUNS / TF.run_name(n)
    keep_last(rd.name)
    rc = TF.cmd_train(n)
    d = json.loads((rd / "done.json").read_text())
    if not rc and not d["diverged"] and "last_file" not in d:
        TF.put(rd / "done.json", d | {"last_file": "last_epoch.pt", "last_sha256": TF.sha(rd / "last_epoch.pt"), "last_miou": d["miou"][str(d["epoch"])]})
    return rc


# ------------------------------------------------------------------------------------------------------- the card
def three(d: dict) -> dict:
    return {"lowest loss": d["best"]["ce"], "L3 mIoU there": d["best"]["miou"]["L3"], "best L3 mIoU": d["top_miou"]["L3"]}


def same_read(x: list, want: list) -> bool:
    """[loss, mIoU] as stored: within 0.001 and 0.1 point."""
    return abs(x[0] - want[0]) < 1e-3 and abs(x[1] - want[1]) < 0.1


def cmd_cross(a) -> int:
    import torch
    import torch.nn.functional as F
    gpu = PX.card(a.expect_gpu)
    use_unet()
    D, out, ok = Data("pixels"), {}, True
    val = np.sort(D.v.view[D.v.split == "val"].to_numpy())
    for s in SEEDS:
        rd = OTHER_CARD / UNET.format(image="pixels", seed=s)
        d = json.loads((rd / "done.json").read_text())
        if TF.sha(rd / d["best_file"]) != d["best_sha256"]:
            raise SystemExit("the stored weights are not the run's")
        m = TF.build("pixels", "unet", [3], s)
        m.load_state_dict(torch.load(rd / d["best_file"], map_location="cpu", weights_only=True))
        m.cuda().eval()
        got = {}
        for name in ("pixels", "cleaned"):                                              # the second is the control: the cleaned image's normalisation
            loss, n, cm = 0.0, 0, np.zeros((18, 18))
            with torch.no_grad():
                for x, y in D.batches(val):
                    x, y = x.cuda(), y.cuda().long()
                    with torch.autocast("cuda", dtype=torch.float16):
                        q = TF.forward(m, x, name)
                    q, L = q.float(), y > 0
                    n += int(L.sum())
                    loss += float(F.cross_entropy(q, y, ignore_index=0, reduction="sum"))
                    q[:, 0] = -torch.inf
                    cm += torch.bincount((y[L] - 1) * 18 + q.argmax(1)[L] - 1, minlength=324).reshape(18, 18).cpu().numpy()
            got[name] = [loss / n, TF.score(cm)]
        want = [d["best"]["ce"], d["best"]["miou"]["L3"]]
        out[f"seed {s}"] = {"stored": want, "here": got["pixels"], "ctrl_other_normalisation": got["cleaned"], "ok": same_read(got["pixels"], want), "ctrl": not same_read(got["cleaned"], want)}
        ok &= out[f"seed {s}"]["ok"] and out[f"seed {s}"]["ctrl"]
    r = {"when": TF.now(), "ok": ok, "gpu": gpu, "code_sha256": CODE, **out}
    TF.put(TF.OUT / "cross.json", r)
    print(json.dumps(r, indent=1))
    return 0 if ok else 1


def card_parts(new: dict, old: dict, cross: dict) -> dict:
    return {"the stored networks read the same here": cross["ok"], "same first weights": new["init_sha256"] == old["init_sha256"], "same crops": new["views"] == old["views"],
            "first epoch's training loss within 2%": abs(new["train_loss"]["1"] / old["train_loss"]["1"] - 1) < 0.02, "other crop's image": new["wrong_image_ok"],
            "not diverged": not new["diverged"]}


def cmd_card(a) -> int:
    old = {s: json.loads((OTHER_CARD / UNET.format(image="pixels", seed=s) / "done.json").read_text()) for s in SEEDS}
    new = json.loads((BASE / "unet_fixed" / "runs" / UNET.format(image="pixels", seed=42) / "done.json").read_text())
    x = {s: three(d) for s, d in old.items()}
    p, n = card_parts(new, old[42], json.loads((BASE / "unet_fixed" / "cross.json").read_text())), three(new)
    gap = {k: abs(x[42][k] - x[43][k]) for k in n}
    r = {"when": TF.now(), "ok": all(p.values()), "parts": p, "this_card": [new["gpu"], n], "other_card": [old[42]["gpu"], x[42]], "gap": gap,
         "end_numbers_inside_the_other_cards_seed_gap": {k: abs(n[k] - x[42][k]) <= gap[k] for k in gap}, "minutes": new["seconds"] / 60, "card_memory_GB": new["card_memory_GB"]}
    TF.put(BASE / "unet_fixed" / "card.json", r)
    print(json.dumps(r, indent=1))
    return 0 if r["ok"] else 1


# --------------------------------------------------------------------------------------------------- the statements
def side(c: dict, bar: float = 0.0) -> int:
    """Where one difference's interval lies: above, below, or reaching the bar."""
    return 1 if c["ci"][0] > bar else -1 if c["ci"][1] < -bar else 0


def short_of(c: dict) -> str:
    """What a difference above 0 lacks for a finding."""
    return " and ".join(w for w, x in (("under 3 points", c["difference"] < BAR), ("within a seed gap", not c["over_gaps"])) if x)


def back(c: dict) -> str:
    if side(c) < 0:
        return "TerraMind is worse with finer tokens, and we do not know why"
    if side(c) == 0:
        return "We did not find that finer tokens help TerraMind"
    if short_of(c):
        return f"With finer tokens (an image that is also cleaner) TerraMind scores higher, but {short_of(c)}: not a finding"
    return "For TerraMind too, finer tokens (an image that is also cleaner) win back part of the lost accuracy"


def lost(c: dict) -> str:
    if side(c) <= 0:
        return "what is still lost with finer tokens is not shown"
    if short_of(c):
        return f"pixels still score higher than finer tokens, but {short_of(c)}: not a finding"
    return "part of the detail is still lost with finer tokens"


def more(c: dict) -> str:
    if c["ci"][0] <= 0 <= c["ci"][1] or not c["over_gaps"]:
        return "level"
    return "more" if c["difference"] > 0 else "fewer"


def fits(c: dict) -> str:
    return RD.agreement(c).replace("TerraMind ", "")                                   # Section 7's rule: more, as, less consistent, or not settled


def share(top: list, low: list, high: list, quotable: bool) -> list:
    """Seed by seed, (top - low) / (high - low), each argument a list of (point, replicates)."""
    if not quotable:
        return []
    return [{"point": float((t[0] - l[0]) / (h[0] - l[0])), "ci": [float(q) for q in R.interval((t[1] - l[1]) / (h[1] - l[1]))]} for t, l, h in zip(top, low, high)]


def share_text(x: list) -> str:
    """Each seed's new share against that seed's own old interval."""
    if not x:
        return "The share cannot be read: pixels minus normal reaches 0 on a seed"
    w = {1 if q["point"] > OLD_SHARE[s][1] else -1 if q["point"] < OLD_SHARE[s][0] else 0 for s, q in zip(SEEDS, x)}
    return {(0,): "The share holds at a fixed length", (1,): "Finer tokens win back more than we said", (-1,): "Finer tokens win back less than we said"}.get(tuple(w), "The share is not settled")


def seeded(c: dict, each: list, yes: str, some: str, no: str) -> str:
    """6.13's rule: the mean at least 3, its interval and each seed's own above 0. The seed gap is said beside and decides nothing."""
    if side(c) < 1 or not all(q[0] > 0 for q in each):
        return no
    return (yes if c["difference"] >= BAR else some) + ("" if c["over_gaps"] else " (within a seed gap)")


DETAIL = ("finer tokens carry detail that the normal ones drop", "some finer detail, less than the bar", "the gain cannot be credited to finer tokens")
STILL = ("detail is still lost with finer tokens", "some still lost, less than the bar", "what is still lost is not shown")


def across(first: str, other: str, a: int, b: int) -> str:
    """The first save gives the statement; a and b say where each save's interval lies. A gain that the other save does not show depends on it."""
    if a == b or (a and first == "level"):
        return first
    if a:
        return f"it depends on which save is read: {first} | at the other save: {other}"
    return f"{first} (at the other save the interval lies {'above' if b > 0 else 'below'} 0)"


# -------------------------------------------------------------------------------------------------------- the reads
def runs_of(family: str) -> dict:
    if family == "unet":
        return {k: [UNET.format(image=k, seed=s) for s in SEEDS] for k in FILES} | {"pixels_other": [UNET.format(image="pixels", seed=s) + "_other_card" for s in SEEDS]}
    return {k: [TMIND.format(image=k, seed=s) for s in SEEDS] for k in ("pixels", "rebuilt", "finer")} | {"pixels_other": [TMIND.format(image="pixels", seed=44)]}


def checked(name: str, seed: int, image: str, family: str) -> dict:
    """A finished run that started from its seed's weights, saw its seed's crops, and needs its image."""
    d = json.loads((TF.RUNS / name / "done.json").read_text())
    ref = recorded(image, seed) if family == "unet" else json.loads((TF.RUNS / TMIND.format(image="rebuilt", seed=seed) / "done.json").read_text())
    if d["diverged"] or d["epoch"] != 25 or not (d["wrong_image_ok"] and d["top_ok"] and d["reread_ok"]):
        raise SystemExit(FAIL + f"{name} is not a finished, checked run")
    if family == "unet" and seed not in FIRST:
        FIRST[seed] = first_weights(seed)
    if not same_start(d, FIRST[seed] if family == "unet" else ref["init_sha256"], ref["views"]):
        raise SystemExit(FAIL + f"{name}: other first weights or other crops than its seed's")
    return d


def wrong_l3(name: str, save: str) -> tuple:
    """L3 mIoU of the maps and of the maps written from another crop's image, on test."""
    truth, d, out = np.load(R.OUT / "labels" / "truth_L3.npy", mmap_mode="r"), TF.RUNS / name / f"maps_test_{save}", []
    for f in ("argmax_L3", "wrong_L3"):
        m, cm = np.load(d / f"{f}.npy", mmap_mode="r"), np.zeros((18, 18))
        if len(m) != len(truth):
            raise SystemExit(FAIL + f"{name}: not the test crops")
        for i in range(0, len(m), 256):
            t, q = np.asarray(truth[i:i + 256]), np.asarray(m[i:i + 256])
            L = t > 0
            cm += np.bincount((t[L].astype(np.int64) - 1) * 18 + q[L] - 1, minlength=324).reshape(18, 18)
        out.append(100 * float(R.miou(cm)))
    return tuple(out)


def cmd_predict(a) -> int:
    if a.family == "unet":
        use_unet()
    return RD.cmd_predict(argparse.Namespace(run=a.run, split=a.split, save=a.save, draws=False, limit=a.limit, expect_gpu=a.expect_gpu))


def cmd_count(a) -> int:
    return RD.cmd_count(argparse.Namespace(who=a.who, ways=a.ways))


def cmd_read(a) -> int:
    g = json.loads((BASE / "finer_gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the gate has not passed on this version")
    arms, W, unet = runs_of(a.family), R.boot_weights(RD.SCENES), a.family == "unet"
    if a.family == "unet" and a.no_cleaned:
        del arms["cleaned"]
    for k, v in arms.items():
        for n, s in zip(v, SEEDS):
            if unet or k != "pixels_other":
                checked(n, s, "pixels" if k == "pixels_other" else k, a.family)
    if unet and not json.loads((TF.OUT / "card.json").read_text())["ok"]:
        raise SystemExit(FAIL + "this card did not repeat the pixel run")
    keys = ("miou3",) if unet else ("miou1", "miou2", "miou3", "agree", "right", "wrong_agree")
    out, say, at = {}, {}, {}
    for save in ("loss", "score") if unet else ("score", "loss"):                       # the first gives the statement
        st = {k: [RD.stats(RD.load(f"{n}@{save}", "tree" if unet else "alone"), W) for n in v] for k, v in arms.items()}
        ctrl = {n: wrong_l3(n, save) for v in arms.values() for n in v}
        if not all(w < 0.5 * f for f, w in ctrl.values()) or any(abs(ctrl[n][0] - st[k][i]["miou3"][0]) > 1e-6 for k, v in arms.items() for i, n in enumerate(v)):
            raise SystemExit(FAIL + f"another crop's image, or the counts do not match the maps: {ctrl}")
        m = {k: RD.mean(v) for k, v in st.items()}
        diff = lambda x, y: {q: RD.compare(m[x], m[y], q) for q in keys}
        each = lambda x, y: [R.interval(p["miou3"][1] - q["miou3"][1]) for p, q in zip(st[x], st[y])]
        cols = lambda k: [q["miou3"] for q in st[k]]
        D = {f"{x} minus {y}": diff(x, y) for x, y in [("finer", "rebuilt"), ("pixels", "finer"), ("pixels", "rebuilt")] + ([("finer", "cleaned")] if "cleaned" in arms else [])}
        if not unet:                                                                    # beside: the pixel arm with its third seed
            m["pixels, three seeds"] = RD.mean(st["pixels"] + st["pixels_other"])
            D["pixels, three seeds minus finer"] = diff("pixels, three seeds", "finer")
        sh = share(cols("finer"), cols("rebuilt"), cols("pixels"), all(q[0] > 0 for q in each("pixels", "rebuilt")))
        fr, pf = D["finer minus rebuilt"], D["pixels minus finer"]
        if unet:
            t = {"share": share_text(sh), "still lost": seeded(pf["miou3"], each("pixels", "finer"), *STILL)}
            if "cleaned" in arms:
                t["finer detail"] = seeded(D["finer minus cleaned"]["miou3"], each("finer", "cleaned"), *DETAIL)
            w = {k: int(x not in (DETAIL[2], STILL[2])) for k, x in t.items() if k != "share"}
        else:
            t = {"accuracy": back(fr["miou3"]), "still lost": lost(pf["miou3"]), "levels fit the tree": fits(fr["agree"]),
                 "all three right": more(fr["right"]), "all three agree on a wrong answer": more(fr["wrong_agree"])}
            w = {"accuracy": side(fr["miou3"]), "still lost": side(pf["miou3"]), "levels fit the tree": side(fr["agree"], 0.02), "all three right": side(fr["right"]),
                 "all three agree on a wrong answer": side(fr["wrong_agree"])}
        say[save], at[save] = t, w
        by = {f"{x} minus {y}": [float(p["miou3"][0] - q["miou3"][0]) for p, q in zip(st[x], st[y])] for x, y in (("finer", "rebuilt"), ("pixels", "rebuilt"), ("pixels", "finer"))}
        out[save] = {"L3_differences_by_seed": by, "seeds": {k: {q: m[k][q]["seeds"] for q in keys} for k in arms}, "differences": D, "share_won_back_L3_by_seed": sh, "statements": t,
                     "another_crop": {n: c[1] for n, c in ctrl.items()}}
        if unet:                                                                        # beside: the same share with the other card's pixel runs
            out[save]["share_with_the_other_cards_pixels"] = share(cols("finer"), cols("rebuilt"), cols("pixels_other"), all(q[0] > 0 for q in each("pixels_other", "rebuilt")))
    first, other = list(say)
    final = {k: across(x, say[other][k], at[first][k], at[other][k]) if k in at[first] else x + ("" if x == say[other][k] else f" (at the other save: {say[other][k]})") for k, x in say[first].items()}
    TF.put(TF.OUT / f"read_{a.family}.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "statements": final, "first_save": first, "saves": out})
    md = [f"# {'The token U-Nets at 25 epochs' if unet else 'TerraMind on the image rebuilt from the finer tokens'} ({TF.now()}; MM-5B test crops, seeds 42 and 43)", ""]
    md += [f"- **{k}:** {x}" for k, x in final.items()]
    for save in say:
        md += ["", f"## {'Lowest-loss' if save == 'loss' else 'Best-scoring'} save", "", "| image | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
        md += [f"| {k} | " + " | ".join(" / ".join(f"{z:.{3 if q == 'agree' else 2}f}" for z in x[q]) for q in keys) + " |" for k, x in out[save]["seeds"].items()]
        for n, x in out[save]["differences"].items():
            md += ["", f"**{n}**", "", "| | difference | 95% interval | largest seed gap |", "|---|---|---|---|"]
            md += [f"| {q} | {c['difference']:+.3f} | {c['ci'][0]:+.3f} to {c['ci'][1]:+.3f} | {c['largest_seed_gap']:.3f} |" for q, c in x.items()]
        pc = lambda v: ", ".join(f"{100 * q['point']:.0f}% [{100 * q['ci'][0]:.0f}, {100 * q['ci'][1]:.0f}]" for q in v) or "not quoted"
        md += ["", f"Share won back at L3, by seed: {pc(out[save]['share_won_back_L3_by_seed'])}", "In points, by seed: "
               + "; ".join(f"{n} {', '.join(f'{z:+.2f}' for z in v)}" for n, v in out[save]["L3_differences_by_seed"].items())]
        md += [f"With the other card's pixel runs: {pc(out[save]['share_with_the_other_cards_pixels'])}"] if unet else []
    (TF.OUT / f"read_{a.family}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# --------------------------------------------------------------------------------------------------------- the gate
def cmd_gate(a) -> int:
    r = {}
    st = {k: json.loads((PX.CACHE / f"{f}_stats.json").read_text()) for k, f in FILES.items()}
    same = lambda x, y: x["mean"] == y["mean"] and x["std"] == y["std"]
    r["F1"] = {"ok": all(same(st[k], recorded(k, s)["stats"]) for k in FILES for s in SEEDS)
               and all((PX.CACHE / f"{FILES[k]}.npy").stat().st_mtime < OLD[k, 42].stat().st_mtime for k in FILES),
               "ctrl": not any(same(st[j], recorded(k, 42)["stats"]) for j in FILES for k in FILES if j != k)}
    from eo.geobench.s2 import dihedral
    D = {k: Data(k) for k in FILES}
    p = D["pixels"]
    vs = np.sort(p.v.view[p.v.split != "test"].to_numpy())
    vs = vs[np.linspace(0, len(vs) - 1, 160).astype(int)]
    near, turned, labels, whole = {}, [], [], []
    for k in ("rebuilt", "finer", "cleaned"):
        e = lambda x, y: float(np.sqrt(np.mean((x.astype(np.float32) - y.astype(np.float32)) ** 2)))
        own = [e(D[k].image(v), p.image(v)) for v in vs]
        nxt = [e(D[k].image(v), p.image(w)) for v, w in zip(vs, np.roll(vs, 40))]
        near[k] = [float(np.mean(np.array(own) < nxt)), float(np.sqrt(np.mean(np.square(own))))]
        turned += [np.array_equal(D[k].image(v), dihedral(D[k].x[p.row_of[int(v)]], p.k_of[int(v)])) for v in vs[:20]]
        labels += [np.array_equal(D[k].label(v), p.label(v)) for v in vs[:20]]
        whole += [(D[k].x.n, tuple(D[k].x.shape), D[k].x.dtype) == (p.x.n, tuple(p.x.shape), p.x.dtype)]
    finer = {k: not np.array_equal(D["finer"].image(vs[0]), D[k].image(vs[0])) for k in ("pixels", "rebuilt", "cleaned")}
    r["F2"] = {"ok": all(q[0] >= 0.95 for q in near.values()) and all(turned) and all(labels) and all(whole) and all(finer.values()),
               "ctrl": all(q[1] < 0.3 for q in near.values()), "nearer_its_own_crop_and_error": near}
    h = {s: PX.net_hash(PX.build_net(s)) for s in SEEDS}
    # the finished runs themselves, against their own seed and, as the control, against the other one
    done = {(k, s): json.loads((BASE / "unet_fixed" / "runs" / UNET.format(image=k, seed=s) / "done.json").read_text()) for k in FILES for s in SEEDS}
    w0, old = {s: first_weights(s) for s in SEEDS}, {(k, s): recorded(k, s)["views"] for k in FILES for s in SEEDS}
    r["F3"] = {"ok": all(h[s] == recorded(k, s)["init_sha256"] for k in FILES for s in SEEDS) and all(same_start(d, w0[s], old[k, s]) for (k, s), d in done.items()),
               "ctrl": h[42] != h[43] and not any(same_start(d, w0[85 - s], old[k, s]) or same_start(d, w0[s], old[k, 85 - s]) for (k, s), d in done.items())}
    c = lambda d, lo, hi, gap: {"difference": d, "ci": [lo, hi], "over_gaps": abs(d) > gap}
    w = lambda *x: share_text([{"point": q} for q in x])
    reps = np.linspace(-1, 1, 11)
    q = share([(35.0, 35 + reps)], [(25.0, 25 + reps)], [(45.0, 45 + reps)], True)
    up, low = [[1, 9], [1, 9]], [[-1, 9], [1, 9]]
    run = {"init_sha256": "a", "views": {"0": "v"}, "train_loss": {"1": 1.0}, "wrong_image_ok": True, "diverged": None}
    cards = [run | {"train_loss": {"1": 1.01}}, run | {"train_loss": {"1": 1.03}}, run | {"init_sha256": "b"}, run | {"views": {"0": "w"}}, run | {"diverged": {"epoch": 3}}, run | {"wrong_image_ok": False}]
    got = {"back": [back(x) for x in (c(6, 4, 8, 2), c(2, 1, 3, 1), c(6, 4, 8, 7), c(2, 1, 3, 4), c(3, -1, 7, 1), c(-4, -6, -2, 1))],
           "lost": [lost(x) for x in (c(6, 4, 8, 2), c(2, 1, 3, 1), c(6, 4, 8, 7), c(3, -1, 7, 1), c(-4, -6, -2, 1))],
           "more": [more(x) for x in (c(2, 1, 3, 1), c(-2, -3, -1, 1), c(2, 1, 3, 4), c(1, -1, 3, 0))],
           "fits": [fits(x) for x in (c(.05, .03, .07, .01), c(.01, -.01, .03, .01), c(-.05, -.07, -.03, .01), c(-.03, -.06, 0, .01))],
           "share": [w(.5, .5), w(.7, .8), w(.1, .3), w(.37, .37), w(.7, .5), w(.7, .1), share_text([])],
           "detail": [seeded(x, y, "yes", "some", "no") for x, y in ((c(5, 3, 7, 2), up), (c(5, 3, 7, 6), up), (c(2, 1, 3, 1), up), (c(5, 3, 7, 2), low), (c(5, -1, 7, 2), up))],
           "side": [side(c(1, .01, .05, 0), .02), side(c(1, .03, .05, 0), .02), side(c(-1, -.05, -.03, 0), .02), side(c(-1, -3, -1, 0))],
           "across": [across("a", "b", 1, 1), across("a", "b", 1, 0), across("a", "b", 1, -1), across("a", "b", 0, 1), across("a", "b", 0, -1), across("level", "more", 1, 0)],
           "one_share": [round(q[0]["point"], 6), share([], [], [], False)],
           "card": [all(card_parts(x, run, {"ok": o}).values()) for x, o in [(x, True) for x in cards] + [(cards[0], False)]],
           "same_read": [same_read([.3860, 42.8], [.3859, 42.78]), same_read([.3880, 42.78], [.3859, 42.78]), same_read([.3859, 42.6], [.3859, 42.78])]}
    b1, b2 = "With finer tokens (an image that is also cleaner) TerraMind scores higher, but ", "pixels still score higher than finer tokens, but "
    want = {"back": ["For TerraMind too, finer tokens (an image that is also cleaner) win back part of the lost accuracy", b1 + "under 3 points: not a finding", b1 + "within a seed gap: not a finding",
                     b1 + "under 3 points and within a seed gap: not a finding", "We did not find that finer tokens help TerraMind", "TerraMind is worse with finer tokens, and we do not know why"],
            "lost": ["part of the detail is still lost with finer tokens", b2 + "under 3 points: not a finding", b2 + "within a seed gap: not a finding"] + ["what is still lost with finer tokens is not shown"] * 2,
            "more": ["more", "fewer", "level", "level"], "fits": ["more consistent", "as consistent", "less consistent", "not settled"],
            "share": ["The share holds at a fixed length", "Finer tokens win back more than we said", "Finer tokens win back less than we said", "The share is not settled", "The share is not settled",
                      "The share is not settled", "The share cannot be read: pixels minus normal reaches 0 on a seed"],
            "detail": ["yes", "yes (within a seed gap)", "some", "no", "no"], "side": [0, 1, -1, -1],
            "across": ["a", "it depends on which save is read: a | at the other save: b", "it depends on which save is read: a | at the other save: b", "a (at the other save the interval lies above 0)",
                       "a (at the other save the interval lies below 0)", "level"],
            "one_share": [0.5, []], "card": [True, False, False, False, False, False, False], "same_read": [True, False, False]}
    r["F4"] = {"ok": got == want, "ctrl": got != want | {"share": want["share"][::-1]}, "got": got}
    ok = all(x["ok"] and x["ctrl"] for x in r.values())
    TF.put(BASE / "finer_gate.json", {"when": TF.now(), "ok": ok, "code_sha256": CODE, **r})
    print(json.dumps(r, indent=1), "\ngate", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gate"), sub.add_parser("card")
    p = {n: sub.add_parser(n) for n in ("train", "predict", "count", "read")}
    for q in p.values():
        q.add_argument("family", choices=("finer", "unet"))
    p["cross"] = sub.add_parser("cross")
    p["cross"].add_argument("family", choices=("unet",))
    for n in ("train", "predict", "cross"):
        p[n].add_argument("--expect-gpu", required=True)
    p["train"].add_argument("--seed", type=int, choices=SEEDS, required=True)
    p["train"].add_argument("--image", choices=tuple(FILES), default="finer", help="the U-Net's; TerraMind here always takes the finer one")
    p["train"].add_argument("--smoke", choices=("cpu", "gpu"))
    p["predict"].add_argument("--run", required=True)
    p["predict"].add_argument("--save", choices=("score", "loss"), required=True)
    p["predict"].add_argument("--split", choices=("val", "test"), default="test")
    p["predict"].add_argument("--limit", type=int, default=0)
    p["count"].add_argument("--who", required=True)
    p["count"].add_argument("--ways")
    p["read"].add_argument("--no-cleaned", action="store_true")
    a = ap.parse_args()
    return {"gate": cmd_gate, "card": cmd_card, "cross": cmd_cross, "train": cmd_train, "predict": cmd_predict, "count": cmd_count, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
