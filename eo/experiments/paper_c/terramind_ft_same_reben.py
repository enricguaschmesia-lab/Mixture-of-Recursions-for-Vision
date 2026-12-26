#!/usr/bin/env python
"""Paper C: terramind_ft_same.py's first part on reBEN: our pretrained decoder trained as TerraMind-B's token arm was there, from the same
stored S2 and S1 tokens, with one decoder per level.

The loop, patches, views, UPerNet decoders, loss, length (14 epochs), saves, maps and counts are terramind_ft.py's, terramind_ft_reben.py's and
terramind_ft_read_reben.py's, unchanged. The network is terramind_ft_same.py's, with a second sensor: the sequence is the S2 block, the S1 block
and the S2 block again, and the features are the last block's 196 image tokens after layers 7, 14, 21 and 29.

    ref                                CPU, `.venv`  our repo's own model on a few patches, for H1
    gate [--only H1,..]                CPU  H1-H7
    cost    --expect-gpu CARD          a few steps on training patches; nothing saved, nothing scored; memory, time, half precision
    next                               CPU  the next run, or the choice
    train   --lr X --seed S --expect-gpu CARD
    predict --run R --save score|loss --expect-gpu CARD               the test patches; needs same_reben/reben_GO_TEST
    count   --who R@score|loss         CPU
    read                               CPU
H1 the port gives our repo's hidden states, from the ids our repo's dataset writes (controls: another patch's; positions restarted at the copy;
   the two sensors swapped)
H2 the first weights are the base file's, tensor by tensor, both sensors' rows of the table among them (control: a random start)
H3 each token of the last block sees the whole patch of both sensors (control: the first block does not see S1)
H4 the rates' rule on made-up scores, and on the token arm's own runs it gives the stored choice (control: another margin changes the choice)
H5 every statement comes out of planted numbers, the worst for us and both datasets together among them (control: another case's)
H6 a run stopped after an epoch and resumed ends at the same weights (control: another seed); it saw the token arm's patches
H7 half precision holds an activation past 65,504 and stays close to full precision (terramind_ft_same.py's G4, the same block code)
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("TMFT_BASE", "/data/enric/reports/paper_c/consistency/tmft"))
os.environ["TMFT_SAME_OUT"] = os.environ.get("TMFT_SAME_REBEN_OUT", str(BASE / "same_reben"))
sys.path[:0] = [str(HERE.parents[2]), str(HERE)]
import numpy as np                                                                    # noqa: E402
import terramind_ft_same as S                                                         # noqa: E402  (sets TMFT_OUT to this script's folder)

OUT, MARGIN = S.OUT, S.MARGIN
CODE = hashlib.sha256((hashlib.sha256(Path(__file__).read_bytes()).hexdigest() + S.CODE).encode()).hexdigest()
BLOCK, COPY, LENGTH = 198, 2 * 198 + 1, 3 * 198
START, FULL, DECAY, STEPS = (1e-4, 2e-5), 10, 4, 625
TM = "reben_tokens_all_upernet_lr2e-05_f10d4_s{}"
VIEWS_OF = {42: TM.format(42), 43: TM.format(43), 44: "reben_pixels_all_upernet_lr2e-05_f10d4_s44"}      # the pixel run saw seed 44's patches
MM5B = Path(os.environ.get("TMFT_SAME_MM5B", str(BASE / "same" / "read_first_part.json")))
A, B = "TerraMind-B minus ours, one recipe", "ours in this recipe minus our way"

#: terramind_ft_same.py's sentences with this dataset's name and number
MM_NETS, MM_WAY = S.NETS, S.WAY
S.NETS = {k: v.replace("at L3", "at L3 on reBEN").replace("reads 57.5", "reads 41.4") for k, v in MM_NETS.items()}
S.WAY = {k: v.replace("at L3", "at L3 on reBEN").replace("L3 score by", "L3 score on reBEN by") for k, v in MM_WAY.items()}
S.KEYS = (*S.KEYS, "miou3_common")


# ------------------------------------------------------------------------------------------------------ the network
def rows() -> list:
    """(first code, BO, EO) of the two sensors in our base's table."""
    from eo.data import eo_vocab_nc as V
    return [(int(i.codebook_offset), int(i.bo_id), int(i.eo_id)) for i in (V.get_modality("S2L2A"), V.get_modality("S1GRD"))]


def network():
    import torch
    from torch import nn

    class Two(S.network()):
        """(B, 2, 14, 14) codes, S2 then S1 -> twelve feature maps, of which the decoders take 2, 5, 8 and 11. The table keeps the 2 x 15,362
        rows that these blocks use."""

        def __init__(self, pretrained: bool):
            super().__init__(pretrained)
            s2, t = self.embed_tokens.weight.data, torch.empty(S_ROWS, S.DIM)
            nn.init.normal_(t, 0.0, S.STD)
            if pretrained:
                t = S.base_weights(*rows()[1])["embed_tokens.weight"]
            self.embed_tokens = nn.Embedding.from_pretrained(torch.cat([s2, t]), freeze=False)

        def tokens(self, x):
            b = len(x)
            one = lambda i: torch.cat([x.new_full((b, 1), 15360), x[:, i].reshape(b, 196), x.new_full((b, 1), 15361)], 1) + i * S_ROWS
            return torch.cat([one(0), one(1), one(0)], 1)

        def forward(self, x):
            h = self.states(self.tokens(x))
            f = [h[i][:, COPY:COPY + 196] for i in S.TAKE]
            return [f[i // 3] for i in range(12)]
    return Two


S_ROWS = 15360 + 2


def swap(read: bool = False):
    """Put our network into reBEN's loop, at the token arm's length; `read`: the reader's parts too. Returns the loop's module."""
    import torch
    import terramind_ft as TF
    import terramind_ft_cost as C
    import terramind_ft_reben as RB
    if read:
        import terramind_ft_read as RD
        import terramind_ft_read_reben as RR
        RD.OUT = BASE                                                         # its own files: the lead and our stored maps
        RR.install()
        RD.OUT, RD.COUNTS = OUT, OUT / "counts_reben"
        if not (OUT / "reben_GO_TEST").exists():
            TF.Data = RB.Data                                                 # no test patch is known
    keep = TF.Data
    RB.install(FULL, DECAY)
    if read:
        TF.Data = keep

    def build(source, decoder, levels=(1, 2, 3), seed=42, pretrained=True):
        if source != "tokens" or decoder != "upernet":
            raise SystemExit("one recipe only: the stored tokens and the UPerNet decoders")
        torch.manual_seed(seed)
        m = torch.nn.Module()
        m.encoder = network()(pretrained)
        m.levels = torch.nn.ModuleDict({f"L{k}": C.Level(m.encoder.out_channels, decoder, C.CLASSES["reben"][k - 1]) for k in levels})
        torch.set_float32_matmul_precision("highest")
        return m
    TF.build, TF.forward = build, lambda m, x, source: m.encoder(x)
    TF.run_name = lambda a: f"ours_pretrained_lr{a.lr:g}_s{a.seed}" + ("_smoke" if a.smoke else "")
    return TF


# -------------------------------------------------------------------------------------------------------- the runs
def gated() -> None:
    g = json.loads((OUT / "gate.json").read_text())
    if not (g["ok"] and g["code_sha256"] == CODE):
        raise SystemExit("the gate has not passed on this version")


def cmd_train(a) -> int:
    if not a.smoke:
        gated()
    return swap().cmd_train(argparse.Namespace(cmd="train", way="all", decoder="upernet", lr=a.lr, schedule="fixed", full=FULL, decay=DECAY, seed=a.seed, input="tokens",
                                               levels=[1, 2, 3], checkpoint=False, smoke=a.smoke, repeat=False, die_after=a.die_after, expect_gpu=a.expect_gpu, added_by=CODE))


def decide(done: dict, margin: float = MARGIN) -> dict:
    """{(rate, seed): (mean selection mIoU over the levels, L3's)} -> the next run, or the choice. The token arm's rule on reBEN (tmft/kit/
    next_reben.py): 1e-4 and 2e-5 at seed 42, then one rate five times beyond the better (and, if that one is the best, one more, which the token arm
    did not need); the best and, within the margin, the second best run
    seed 43 too and the best mean of two wins; a third seed if the two are more than 3 points apart at L3."""
    for r in START:
        if (r, 42) not in done:
            return {"run": (r, 42)}
    far = 5e-4 if done[1e-4, 42][0] >= done[2e-5, 42][0] else 4e-6
    if (far, 42) not in done:
        return {"run": (far, 42), "why": "one rate beyond the better"}
    all_ = [*START, far]
    if max(all_, key=lambda r: done[r, 42][0]) == far:
        all_.append(2.5e-3 if far == 5e-4 else 8e-7)
        if (all_[-1], 42) not in done:
            return {"run": (all_[-1], 42), "why": "the third rate is the best: one more, once"}
    tried = sorted(all_, key=lambda r: -done[r, 42][0])
    close = [r for r in tried if done[tried[0], 42][0] - done[r, 42][0] <= margin][:2]
    for r in close:
        if (r, 43) not in done:
            return {"run": (r, 43), "why": "second seed"}
    win = max(close, key=lambda r: done[r, 42][0] + done[r, 43][0])
    seeds = [42, 43]
    if abs(done[win, 42][1] - done[win, 43][1]) > S.THIRD:
        if (win, 44) not in done:
            return {"run": (win, 44), "why": "the two seeds are more than 3 points apart at L3"}
        seeds.append(44)
    return {"choice": win, "seeds": seeds, "tried": tried, "close": close, "at_an_end": win in (min(tried), max(tried))}


def finished() -> dict:
    return S.finished("ours", "pretrained")


def cmd_next(a) -> int:
    r = decide(finished())
    print(f"--lr {r['run'][0]:g} --seed {r['run'][1]}" if "run" in r else "CHOICE " + json.dumps(r))
    return 0


def chosen() -> list:
    r = decide(finished())
    if "choice" not in r:
        raise SystemExit("not every run is finished")
    return [f"ours_pretrained_lr{r['choice']:g}_s{s}" for s in r["seeds"]]


def cmd_cost(a) -> int:
    """20 steps on training patches, then one batch in half and in full precision. Nothing is saved or scored."""
    import time
    import torch
    import torch.nn.functional as F
    TF = swap()
    gpu = TF.PX.card(a.expect_gpu)
    D, m = TF.Data("tokens"), TF.build("tokens", "upernet").cuda().train()
    v = np.sort(D.v.view[D.v.split == "train"].to_numpy())[:: 97][:640]
    par = {k: torch.from_numpy(p.astype(np.int64)).cuda() for k, p in TF.parents().items()}
    opt, sc, t, loss, skipped = torch.optim.AdamW(m.parameters(), lr=2e-5, weight_decay=TF.WD), torch.amp.GradScaler("cuda"), [], [], 0
    for x, y in D.batches(v):
        torch.cuda.synchronize()
        t0 = time.time()
        x, y = x.cuda(), y.cuda().long()
        with torch.autocast("cuda", dtype=torch.float16):
            o = TF.heads(m, TF.forward(m, x, "tokens"))
        l = sum(F.cross_entropy(q.float(), par[int(k[1])][y], ignore_index=0) for k, q in o.items()) / 3
        opt.zero_grad(set_to_none=True)
        sc.scale(l).backward()
        sc.unscale_(opt)
        skipped += not math.isfinite(float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)))
        sc.step(opt), sc.update()
        loss.append(float(l.detach()))
        torch.cuda.synchronize()
        t.append(time.time() - t0)
    m.eval()
    x, look = next(D.batches(v[:32]))[0].cuda(), []
    with torch.no_grad():
        full = TF.forward(m, x, "tokens")
        for _ in range(6):
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                half = TF.forward(m, x, "tokens")
                TF.heads(m, half)
            torch.cuda.synchronize()
            look.append(time.time() - t0)
    e, peak = [float((p.float() - q.float()).norm() / p.float().norm()) for p, q in zip(full, half)], torch.cuda.max_memory_reserved() / 2 ** 30
    s, w = float(np.median(t[5:])), float(np.median(look[1:]))
    r = {"when": TF.now(), "gpu": gpu, "seconds_a_step": s, "seconds_a_selection_batch": w, "peak_GB": round(peak, 2), "loss": [loss[0], loss[-1]], "steps_skipped": skipped,
         "half_against_full_precision": max(e), "ok": all(map(math.isfinite, loss[5:] + e)) and max(e) < 0.05 and peak < 11.3, "code_sha256": CODE}
    r["hours_a_run"] = round(((FULL + DECAY) * STEPS * s + (FULL + DECAY + 4) * 125 * w) / 3600, 2)             # 14 looks at selection, 4 at the end
    TF.put(OUT / f"cost_{a.expect_gpu.replace(' ', '')}.json", r)
    print(json.dumps(r, indent=1))
    return 0 if r["ok"] else 1


# --------------------------------------------------------------------------------------------------- maps and counts
def cmd_predict(a) -> int:
    if a.split == "test" and a.run not in chosen():
        raise SystemExit("test maps are written for the chosen runs only, once every run is finished")
    swap(read=True)
    import terramind_ft_read as RD
    return RD.cmd_predict(argparse.Namespace(run=a.run, split=a.split, save=a.save, draws=False, limit=0, expect_gpu=a.expect_gpu))


def cmd_count(a) -> int:
    swap(read=True)
    import terramind_ft_read as RD
    return RD.cmd_count(argparse.Namespace(who=a.who, ways=None))


# ----------------------------------------------------------------------------------------------------- the statements
FITS = {"levels fit the tree, TerraMind-B against ours": A, "levels fit the tree, ours in this recipe against our separate maps": B}
THIRD = {"the two networks": (A, MM_NETS), "our way of training and writing": (B, MM_WAY)}
SAVE = {"score": "best-scoring save", "loss": "lowest-loss save"}


def common(r: dict, k: str) -> str:
    """The clause for a statement at L3 whose words change over the common classes; else nothing."""
    c, all_ = (r["differences"][THIRD[k][0]][q] for q in ("miou3_common", "miou3"))
    return "" if S.size(c) == S.size(all_) else \
        f". Over the classes with at least 1% of the training pixels the same bar says otherwise: {S.size(c)} ({c['difference']:+.1f} [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}])"


def words_of(r: dict) -> dict:
    """one_save's words, with two additions (plan, 19.2): other words over the common classes stand in the same sentence, and what the two
    differences say together when TerraMind-B's network clears the bar."""
    D, w = r["differences"], dict(r["words"])
    for k in THIRD:
        w[k] += common(r, k)
    x, way = D[A]["miou3"], S.size(D[B]["miou3"])
    total = x["difference"] + D[B]["miou3"]["difference"]
    if S.size(x) == "higher" and way == "within the bar":
        w["both together"] = f"Under one recipe TerraMind-B's network stays ahead by {x['difference']:.1f} points; against our own way it was {total:.1f}. Together, our way of training and writing accounts for less than 3 points. " \
                             "Our pretrained decoder is the weaker one here, from the same tokens and under a recipe chosen for TerraMind-B"
    elif S.size(x) == "higher" and way == "not found":
        w["both together"] = f"Under one recipe TerraMind-B's network stays ahead by {x['difference']:.1f} points; against our own way it was {total:.1f}. We did not find that our own way of training and writing costs accuracy, " \
                             "and a cost of 3 points or more is not ruled out"
    else:
        w["both together"] = "no sentence is fixed for the two differences together: each is quoted alone"
    return w


NOT_SAID = ("- *Not to be said, whatever comes out:* that writing maps costs accuracy or consistency (ours in this recipe differs from our own way in three things at once); that the datasets differ, or why.",
            "- *If MM-5B's repeats on the A100s (16.3a) give it other words,* the sentence for both datasets carries them too, or it is split. They are not in here.")


def together(mm, re: dict, RD) -> dict:
    """One sentence for both datasets only if their words are the same, on both, at both saves; else both datasets' words side by side.
    mm, re: save -> terramind_ft_same.one_save's; mm is None while Section 16's first part is not read."""
    if mm is None:
        return {k: "MM-5B's first part has not been read: reBEN is quoted alone, and the text says that MM-5B is missing" for k in (*THIRD, *FITS)}
    out = {}
    for k in (*THIRD, *FITS):
        n, texts = THIRD.get(k) or (FITS[k], None)
        q = "miou3" if texts else "agree"
        c = {d: {s: x[s]["differences"][n][q] for s in SAVE} for d, x in (("MM-5B", mm), ("reBEN", re))}
        word = S.size if texts else (lambda z: S.fits_tree(z, RD))
        w = {d: {s: word(z) for s, z in v.items()} for d, v in c.items()}
        f = "+.1f" if texts else "+.3f"
        sizes = "; ".join(f"{d} " + ", ".join(f"{z['difference']:{f}} [{z['ci'][0]:{f}}, {z['ci'][1]:{f}}] at the {SAVE[s]}" for s, z in v.items()) for d, v in c.items())
        if len({x for v in w.values() for x in v.values()}) == 1:
            one = w["reBEN"]["score"]
            t = S.say({h: v.replace("reads 57.5", "reads 57.5 and 41.4") for h, v in texts.items()}, c["reBEN"]["score"]) if texts else one
            out[k] = f"On MM-5B and on reBEN: {t} ({sizes})"
        else:
            out[k] = "not the same on both datasets, so neither is quoted without the other: " + "; ".join(f"{d}: " + S.both(*(v[s] for s in SAVE)) for d, v in w.items()) + f" ({sizes})"
        for s in SAVE:                                                        # N's two-seed words, where its third seed changes them
            t = re[s].get("two seeds")
            if t and word(t[n][q]) != w["reBEN"][s]:
                out[k] += f". reBEN, {SAVE[s]}, with TerraMind-B's first two seeds alone: {word(t[n][q])} ({t[n][q]['difference']:{f}} [{t[n][q]['ci'][0]:{f}}, {t[n][q]['ci'][1]:{f}}])"
        clause = {s: common(re[s], k) for s in SAVE} if texts else {}
        out[k] += "".join(f". reBEN, {SAVE[s]}{c}" for s, c in clause.items() if c)
    return out


def cmd_read(a) -> int:
    gated()
    TF = swap(read=True)
    import terramind_ft_read as RD
    R = RD.R
    ours, old = chosen(), [TM.format(s) for s in (42, 43)]
    late = [BASE / "runs" / TM.format(44) / "done.json"] + [BASE / "counts_reben" / f"{TM.format(44)}@{q}__{w}.npz" for q in SAVE for w in ("alone", "wrong", "tree", "path")]
    if all(f.exists() for f in late):                                         # N's third seed, only once all of it is there (plan, 19.2)
        old.append(TM.format(44))
    here = lambda n, d: json.loads((d / "runs" / n / "done.json").read_text())
    done, ref = {n: here(n, OUT) for n in ours}, {s: here(n, BASE) for s, n in VIEWS_OF.items()}
    third = {n: here(n, BASE) for n in old[2:]}
    if not all(d["views"] == ref[d["cfg"]["seed"]]["views"] for d in (done | third).values()) or len({d["cfg"]["added_by"] for d in done.values()}) != 1 \
            or ref[42]["views"] == ref[43]["views"] or {d["code_sha256"] for d in (*done.values(), *third.values(), ref[42], ref[43])} != {TF.CODE}:
        raise SystemExit("the read is invalid: the runs did not see the token arm's patches, or ran another version of the loop")
    W = R.boot_weights(RD.SCENES)

    def stats(who: str, folder: Path, way: str = "alone") -> dict:
        RD.COUNTS = folder / "counts_reben"
        return RD.stats(RD.load(who, way), W)
    old_read, res = json.loads((BASE / "reben_read.json").read_text())["saves"], {}
    for save in SAVE:
        st = {"ours": [stats(f"{n}@{save}", OUT) for n in ours], "tm": [stats(f"{n}@{save}", BASE) for n in old], "own": [stats(o, BASE) for o in RD.OURS]}
        wrong = {n: stats(f"{n}@{save}", d, "wrong")["miou3"][0] / max(st[k][i]["miou3"][0], 1e-9) for k, v, d in (("ours", ours, OUT), ("tm", old, BASE)) for i, n in enumerate(v)}
        if max(wrong.values()) >= 0.5:
            raise SystemExit(f"the read is invalid: another patch's tokens read too well: {wrong}")
        m = {k: RD.mean(v) for k, v in st.items()}
        p = old_read[save]["pairs"]["A, TerraMind from our tokens"]
        off = max(abs(x - y) for q in ("miou1", "miou2", "miou3", "agree", "right", "wrong_agree") for got, want in zip((m["tm"][q]["seeds"], m["own"][q]["seeds"]), p[q]["seeds"]) for x, y in zip(got, want))
        apart = abs(m["tm"]["miou3"]["seeds"][0] - p["miou3"]["seeds"][0][1])
        if off > 1e-9 or apart < 1e-3:
            raise SystemExit(f"the read is invalid: the stored arms do not give Section 17's numbers: {off}")
        one = S.one_save(m, RD)
        one["words"] = words_of(one)
        if third:                                                             # N's two-seed words stand beside where they differ
            pair = S.one_save(m | {"tm": RD.mean(st["tm"][:2])}, RD)
            two, one["two seeds"] = words_of(pair), pair["differences"]
            one["words"] = {k: x + (f" [with TerraMind-B's first two seeds alone: {two[k]}]" if two[k] != x else "") for k, x in one["words"].items()}
        res[save] = one | {"seeds": {k: {q: v[q]["seeds"] for q in S.KEYS} for k, v in m.items()}, "another_patch_share": wrong, "stored_numbers_differ_by": off}
        res[save]["coarse to fine"] = {q: x["seeds"] for q, x in RD.mean([stats(o, BASE, "sequence") for o in RD.OURS]).items() if q in S.KEYS}
        res[save]["free"] = {w: {k: {q: x["seeds"] for q, x in RD.mean([stats(o, d, w) for o in v]).items() if q in S.KEYS}
                                 for k, v, d in (("ours", [f"{n}@{save}" for n in ours], OUT), ("tm", [f"{n}@{save}" for n in old], BASE), ("own", list(RD.OURS), BASE))} for w in ("tree", "path")}
    words = {k: S.both(x, res["loss"]["words"][k]) for k, x in res["score"]["words"].items()}
    mm = json.loads(MM5B.read_text()) if MM5B.exists() else None
    two = together(mm and mm["saves"], res, RD)
    TF.put(OUT / "read.json", {"when": TF.now(), "code_sha256": CODE, "counting": RD.COUNTING, "runs": {"ours": ours, "tm": old}, "words": words, "both datasets": two,
                               "MM-5B's read": mm and {"when": mm["when"], "code_sha256": mm["code_sha256"]}, "saves": res})
    q = decide(finished())
    md = [f"# One recipe, the same tokens, on reBEN ({TF.now()}; its 4,000 test patches, a further look at them)", ""] + [f"- **{k}:** {x}" for k, x in words.items()]
    md += [f"- *TerraMind-B's seeds:* " + ("42, 43 and 44" if third else "42 and 43; its seed 44 was not trained and counted when this was read")]
    md += ["", "## Both datasets", ""] + [f"- **{k}:** {x}" for k, x in two.items()] + ["", "## Beside", "", *NOT_SAID]
    md += [f"- *rate:* {q['choice']:g}, seeds {q['seeds']}, tried {sorted(q['tried'])}" + ("; **the best at the end of the range**" if q["at_an_end"] else "")]
    md += S.beside(res, (A, B))
    md += [f"- *L3 over the classes with at least 1% of the training pixels, {n}:* " + "; ".join(f"{SAVE[s]}: {c['difference']:+.1f} [{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}]"
           for s, r in res.items() for c in [r["differences"][n]["miou3_common"]]) for n in (A, B)]
    title = {"tm": "TerraMind-B, pretrained", "ours": "ours, pretrained, this recipe", "own": "ours, our own way (Section 17)"}
    for save, r in res.items():
        row = lambda s: " | ".join(" / ".join(f"{z:.{3 if k == 'agree' else 1}f}" for z in s[k]) for k in S.KEYS)
        md += ["", f"## {SAVE[save].capitalize()}, seed by seed", "", "| each level alone | L1 | L2 | L3 | agreement | all three right, % | agree on a wrong answer, % | L3, common classes |", "|---" * 8 + "|"]
        md += [f"| {title[k]} | {row(s)} |" for k, s in r["seeds"].items()]
        md += [f"| **ours, our own way, coarse to fine (Section 17)** | {row(r['coarse to fine'])} |"]
        for w, x in r["free"].items():
            md += [f"| {title[k]}, {'parents from the tree' if w == 'tree' else 'best path'} | {row(s)} |" for k, s in x.items()]
        for n, x in r["differences"].items():
            md += ["", f"**{n}**: " + "; ".join(f"{k} {c['difference']:+.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}], seed gap {c['largest_seed_gap']:.3f}" for k, c in x.items())]
    (OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# --------------------------------------------------------------------------------------------------------- the gate
def cmd_ref(a) -> int:
    """`.venv`: the ids and positions our repo's own dataset writes for a patch's two sensors, its S2 block again behind them, and transformers'
    own model on them, on four selection patches."""
    import torch
    from eo.data import map_vocab as MV
    from eo.data import reben_dataset as RD
    from transformers import LlamaForCausalLM
    lay = MV.for_total(85680)
    ds = RD.RebenDataset(RD.RebenSpec(split="val", base_vocab=lay.base_vocab, map_layout=lay.name, fmt="3"))
    views = [int(v) for v in np.sort(ds.views.view)[[3, 900, 2100, 3700]]]
    x = [ds.sequence(v) for v in views]
    head = torch.stack([q["input_ids"][:2 * BLOCK] for q in x])
    ids, pos = torch.cat([head, head[:, :BLOCK]], 1), torch.stack([q["position_ids"][:LENGTH] for q in x])      # the third block's positions: our first map's
    turned = torch.cat([head[:, BLOCK:], head[:, :BLOCK], head[:, BLOCK:]], 1)
    m = LlamaForCausalLM.from_pretrained(S.N6, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    with torch.no_grad():
        run = lambda i, p: torch.stack([m.model(input_ids=i, position_ids=p, attention_mask=torch.ones_like(i), output_hidden_states=True, use_cache=False).hidden_states[k] for k in S.TAKE]).numpy()
        out = {"states": run(ids, pos), "restarted": run(ids, torch.where(pos >= 2 * BLOCK, pos - 2 * BLOCK, pos)), "swapped": run(turned, pos)}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "ref.npz", views=np.array(views), ids=ids.numpy(), positions=pos.numpy(), **out)
    print("ref", out["states"].shape)
    return 0


def h1() -> dict:
    import torch
    TF = swap()
    z, D, m = np.load(OUT / "ref.npz"), TF.Data("tokens"), network()(True).eval()
    x = torch.from_numpy(np.stack([D.image(v) for v in z["views"]]))
    ids = m.tokens(x)
    row = torch.cat([torch.cat([torch.arange(15360) + f, torch.tensor([b, e])]) for f, b, e in rows()])
    with torch.no_grad():
        h, feat = m.states(ids), m(x)
    got = np.stack([h[i].numpy() for i in S.TAKE])
    cut = lambda q: q[:, :, COPY:COPY + 196]
    e = lambda p, q: float(max(np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(cut(p), cut(q))))
    kept = all(np.array_equal(feat[j].numpy(), got[i][:, COPY:COPY + 196]) for i, j in enumerate((2, 5, 8, 11)))
    r = {"ids_equal": bool(np.array_equal(row[ids].numpy(), z["ids"])), "positions_in_order": bool((z["positions"] == np.arange(LENGTH)).all()), "error": e(got, z["states"]),
         "features_are_the_states": kept, "ctrl_other_patch": e(np.roll(got, 1, 1), z["states"]), "ctrl_positions_restarted": e(got, z["restarted"]), "ctrl_sensors_swapped": e(got, z["swapped"])}
    return {"ok": r["ids_equal"] and r["positions_in_order"] and kept and r["error"] < 1e-4, "ctrl": min(v for k, v in r.items() if k.startswith("ctrl")) > 100 * max(r["error"], 1e-6), **r}


def h2() -> dict:
    import torch
    from safetensors import safe_open
    f = safe_open(S.N6 / "model.safetensors", "pt")
    w = {k.removeprefix("model."): f.get_tensor(k) for k in f.keys()}
    w["embed_tokens.weight"] = w["embed_tokens.weight"][[i for a, b, e in rows() for i in (*range(a, a + 15360), b, e)]]
    a, b = network()(True), network()(False)
    same = lambda q: sum(torch.equal(q[k], w[k]) for k in w if k in q)
    train = all(p.requires_grad for p in a.parameters())
    a, b = a.state_dict(), b.state_dict()
    return {"ok": set(a) == set(w) and same(a) == len(w) == 263 and train, "ctrl": same(b) == 0, "tensors": len(w), "equal": same(a), "random_equal": same(b), "every_weight_trains": train}


def h3() -> dict:
    import torch
    m, r = network()(True).eval(), {}
    x = torch.randint(0, 15360, (2, 2, 14, 14), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        p = m.states(m.tokens(x))[-1]
        for i, name in enumerate(("S2", "S1")):
            y = x.clone()
            y[:, i, 13, 13] = (y[:, i, 13, 13] + 1) % 15360
            t = m.tokens(y)
            if name == "S2":                                                  # in its first block alone: the copy must read it from there
                t[:, 2 * BLOCK:] = m.tokens(x)[:, 2 * BLOCK:]
            d = p - m.states(t)[-1]
            r[name] = {"smallest_change_in_the_copy": float((d.norm(dim=-1).amin(0) / p.norm(dim=-1).mean())[COPY:COPY + 196].min()), "change_in_the_first_block": float(d[:, :BLOCK - 2].abs().max())}
    return {"ok": min(q["smallest_change_in_the_copy"] for q in r.values()) > 1e-4, "ctrl": r["S1"]["change_in_the_first_block"] == 0.0, **r}


def h4() -> dict:
    def play(f, **kw):
        done, order = {}, []
        for _ in range(12):
            r = decide(done, **kw)
            if "choice" in r:
                return r, order
            order.append(r["run"])
            done[r["run"]] = f(*r["run"])
        raise RuntimeError("no choice")
    hill = lambda top, slope=4.0, s43=0.0: lambda lr, s: (50 - slope * abs(math.log(lr / top) / math.log(5)) + (s43 if s == 43 else 0),) * 2
    a, oa = play(hill(2e-5))
    b, ob = play(hill(1.25e-2))
    low, ol = play(hill(4e-6))
    c, oc = play(lambda lr, s: (50.0, 30.0))
    e, oe = play(hill(1e-4, s43=3.5))
    turned = lambda lr, s: ((52.0 if lr == 2e-5 else 50.0 if lr == 1e-4 else 40.0) + (6.0 if s == 43 and lr == 1e-4 else 0.0), 30.0)
    g, _ = play(turned)
    h, _ = play(turned, margin=1.0)
    lost, _ = play(lambda lr, s: (0.0, 0.0) if lr == 1e-4 else hill(2e-5)(lr, s))
    stored = {}
    for p in (BASE / "runs").glob("reben_tokens_all_upernet_lr*_f10d4_s*/done.json"):
        d = json.loads(p.read_text())
        q = d["miou"][str(d["top"])]
        stored[d["cfg"]["lr"], d["cfg"]["seed"]] = (float(np.mean(list(q.values()))), q["L3"])
    n = decide(stored)
    ok = (a["choice"], oa) == (2e-5, [(1e-4, 42), (2e-5, 42), (4e-6, 42), (2e-5, 43)]) and (b["choice"], ob[3], len(ob), b["at_an_end"]) == (2.5e-3, (2.5e-3, 42), 5, True) \
        and (low["choice"], ol[3], len(ol), low["at_an_end"]) == (4e-6, (8e-7, 42), 5, False) and len(oc) == 5 and not a["at_an_end"] \
        and e["seeds"] == [42, 43, 44] and oe[-1] == (1e-4, 44) and g["choice"] == 1e-4 and lost["choice"] == 2e-5
    return {"ok": ok and len(stored) == 5 and [TM.format(s) for s in n.get("seeds", [])] == [TM.format(42), TM.format(43)] and n["choice"] == 2e-5, "ctrl": h["choice"] == 2e-5,
            "runs": [len(q) for q in (oa, ob, oc, ol, oe)], "the_token_arm": n}


def h5() -> dict:
    import terramind_ft_read as RD
    z, n = np.random.default_rng(0), 1000
    noise = {k: z.normal(0, 0.8, n) for k in ("tm", "ours", "own")}

    def arm(k, l3, gap=0.4, agree=0.9, wide=1.0):
        q = lambda v, w: {"point": float(np.mean(v)), "reps": np.mean(v) + w * noise[k], "seeds": [float(x) for x in v]}
        return {x: q([l3 - gap / 2, l3 + gap / 2], wide) for x in S.KEYS if x != "agree"} | {"agree": q([agree, agree], 0.002)}

    def save(tm, ours, own=18.3, fit=0.77, **kw):
        return S.one_save({"tm": arm("tm", tm, agree=0.93, **kw), "ours": arm("ours", ours, **kw), "own": arm("own", own, agree=fit)}, RD)
    N, Y, F1, F2 = "the two networks", "our way of training and writing", *FITS
    got = {k: [save(*v, **kw)["words"][q] for q in (N, Y)] for k, v, kw in (("worst for us", (33.4, 18.6), {}), ("all in our way", (33.4, 33.1), {}), ("half and half", (33.4, 26), {}),
           ("ours ahead", (33.4, 39), {}), ("small", (33.4, 30.9), {}), ("in a seed gap", (33.4, 29), {"gap": 5.0}), ("wide", (33.4, 33.1), {"wide": 4.0}), ("worse than our way", (33.4, 14), {}))}
    W = S.WAY
    want = {"worst for us": [S.NETS["higher"], W["within the bar"]], "all in our way": [S.NETS["within the bar"], W["higher"]], "half and half": [S.NETS["higher"], W["higher"]],
            "ours ahead": [S.NETS["lower"], W["higher"]], "small": [S.NETS["higher"] + ", but under 3 points: not a finding", W["higher"]],
            "in a seed gap": [S.NETS["higher"] + ", but within a seed gap: not a finding", W["higher"]], "wide": [S.NETS["not found"], W["higher"]], "worse than our way": [S.NETS["higher"], W["lower"]]}
    named = all("on reBEN" in v and "57.5" not in v for v in (*S.NETS.values(), *S.WAY.values())) and "41.4" in S.NETS["lower"]
    bad, level, ahead, near = ({"score": save(*v), "loss": save(*w)} for v, w in (((33.4, 18.6), (33, 18.5)), ((33.4, 33.1), (33, 32.9)), ((33.4, 39), (33, 38)), ((33.4, 18.6), (33, 32.9))))
    t = {"both worst": together(bad, bad, RD), "both ahead": together(ahead, ahead, RD), "apart": together(level, bad, RD), "one save apart": together(near, near, RD), "missing": together(None, bad, RD)}
    joint = {"both worst": all(x.startswith("On MM-5B and on reBEN: ") for x in t["both worst"].values()) and MM_NETS["higher"] in t["both worst"][N] and MM_WAY["within the bar"] in t["both worst"][Y],
             "both ahead": "reads 57.5 and 41.4" in t["both ahead"][N], "apart": t["apart"][N].startswith("not the same") and t["apart"][Y].startswith("not the same") and t["apart"][F1].startswith("On MM-5B and on reBEN"),
             "one save apart": t["one save apart"][N].startswith("not the same"), "missing": all("missing" in x for x in t["missing"].values()),
             "sizes": all(q in t["both worst"][N] for q in ("+14.8", "+14.5")) and "MM-5B +" in t["both worst"][F2]}
    pair = lambda *v, common=None, **kw: words_of(S.one_save({k: arm(k, x, **kw) | ({"miou3_common": arm(k, common[i], **kw)["miou3"]} if common else {}) for i, (k, x) in enumerate(zip(("tm", "ours", "own"), v))}, RD))
    rare = pair(33.4, 26, 18.3, common=(51, 50.8, 41.5))
    more = {"worst": "accounts for less than 3 points" in pair(33.4, 18.6, 18.3)["both together"] and "by 14.8 points; against our own way it was 15.1" in pair(33.4, 18.6, 18.3)["both together"]
            and "by 15.6 points; against our own way it was 15.1" in pair(33.4, 17.8, 18.3)["both together"],
            "the likelier form": "a cost of 3 points or more is not ruled out" in pair(33.4, 19.3, 18.3, wide=2.0)["both together"], "neither": "each is quoted alone" in pair(33.4, 26, 18.3)["both together"],
            "rare classes": rare[N].startswith(S.NETS["higher"]) and "says otherwise: within the bar" in rare[N] and "says otherwise" not in rare[Y], "no clause": pair(33.4, 26, 18.3)[N] == S.NETS["higher"]}
    both = together(bad, {s: S.one_save({k: arm(k, x) | {"miou3_common": arm(k, y)["miou3"]} for k, x, y in (("tm", 33.4, 51), ("ours", 26, 50.8), ("own", 18.3, 41.5))}, RD) for s in SAVE}, RD)
    late = {s: x | {"two seeds": level[s]["differences"]} for s, x in bad.items()}
    seed44, same44 = together(bad, late, RD), together(bad, {s: x | {"two seeds": x["differences"]} for s, x in bad.items()}, RD)
    joint |= {"two seeds say otherwise": seed44[N].startswith("On MM-5B and on reBEN") and seed44[N].count("with TerraMind-B's first two seeds alone: within the bar (+0.") == 2,
              "two seeds say the same": same44 == t["both worst"]}
    joint |= more | {"rare classes, both datasets": both[N].count("says otherwise: within the bar") == 2 and "says otherwise" not in both[Y] + both[F1]}
    return {"ok": got == want and named and all(joint.values()), "ctrl": got != want | {"worst for us": want["ours ahead"]} and pair(33.4, 18.6, 18.3)["both together"] != pair(33.4, 26, 18.3)["both together"] and together(level, bad, RD) != together(bad, bad, RD),
            "joint": joint, "differ": [k for k in want if got[k] != want[k]], "example": t["both worst"], "example_apart": t["apart"][N]}


def tiny(tag: str, *args, resume: bool = False) -> dict:
    import shutil
    import subprocess
    d = OUT / "gate_smoke" / tag                                                      # this gate's own scratch folder
    if d.exists():
        shutil.rmtree(d)
    env = {**os.environ, "TMFT_SAME_REBEN_OUT": str(d), "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""}
    env.pop("TMFT_OUT"), env.pop("TMFT_SAME_OUT")
    go = lambda *x: subprocess.run([sys.executable, __file__, "train", *args, "--smoke", "cpu", "--expect-gpu", "none", *x], env=env, capture_output=True, text=True)
    if resume:
        z = go("--die-after", "1")
        assert z.returncode == 9, z.stderr[-3000:]
    z = go()
    if z.returncode or (resume and "resumed after epoch 1" not in z.stdout):
        raise SystemExit(f"{tag}: rc {z.returncode}\n{z.stdout[-1000:]}\n{z.stderr[-3000:]}")
    r = json.loads(next((d / "runs").glob("*/done.json")).read_text())
    shutil.rmtree(d)
    return r


def h6() -> dict:
    x = {k: tiny(k, "--lr", "1e-4", "--seed", str(s), resume=r) for k, s, r in (("whole", 42, False), ("resumed", 42, True), ("other_seed", 43, False))}
    h, v = {k: q["last_weights_sha256"] for k, q in x.items()}, {s: json.loads((BASE / "runs" / VIEWS_OF[s] / "done.json").read_text())["views"] for s in (42, 43)}
    seen = lambda k, s: all(x[k]["views"][e] == v[s][e] for e in x[k]["views"])
    fine = all(q["encoder_moved"] and not q["diverged"] and math.isfinite(q["best"]["ce"]) for q in x.values())
    return {"ok": h["whole"] == h["resumed"] and fine and seen("whole", 42) and seen("other_seed", 43), "ctrl": h["other_seed"] != h["whole"] and not seen("whole", 43),
            "epochs_compared": len(x["whole"]["views"]), "loop": x["whole"]["code_sha256"], "main_memory_GB": max(q["main_memory_GB"] for q in x.values())}


def cmd_gate(a) -> int:
    import time
    import torch
    torch.set_num_threads(3)
    f = OUT / "gate.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    if res.get("code_sha256") != CODE:
        res = {}
    G = {"H1": h1, "H2": h2, "H3": h3, "H4": h4, "H5": h5, "H6": h6, "H7": S.g4}
    for k in a.only.split(",") if a.only else G:
        t = time.time()
        res[k] = G[k]()
        print(k, json.dumps(res[k], default=str), f"{time.time() - t:.0f} s", flush=True)
    import terramind_ft as TF
    ok = all(res.get(k, {}).get("ok") and res[k].get("ctrl") for k in G)
    TF.put(f, json.loads(json.dumps(res | {"when": TF.now(), "code_sha256": CODE, "ok": ok}, default=str)))
    print("gate", "PASS" if ok else "not passed: " + ", ".join(k for k in G if not (res.get(k, {}).get("ok") and res[k].get("ctrl"))))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {n: sub.add_parser(n) for n in ("ref", "gate", "cost", "next", "train", "predict", "count", "read")}
    p["gate"].add_argument("--only")
    for n in ("cost", "train", "predict"):
        p[n].add_argument("--expect-gpu", required=True)
    p["train"].add_argument("--lr", type=float, required=True)
    p["train"].add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    p["train"].add_argument("--smoke", choices=("cpu", "gpu"))
    p["train"].add_argument("--die-after", type=int, default=0)
    p["predict"].add_argument("--run", required=True)
    p["predict"].add_argument("--save", choices=("score", "loss"), required=True)
    p["predict"].add_argument("--split", choices=("val", "test"), default="test")
    p["count"].add_argument("--who", required=True)
    a = ap.parse_args()
    return {"ref": cmd_ref, "gate": cmd_gate, "cost": cmd_cost, "next": cmd_next, "train": cmd_train, "predict": cmd_predict, "count": cmd_count, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
