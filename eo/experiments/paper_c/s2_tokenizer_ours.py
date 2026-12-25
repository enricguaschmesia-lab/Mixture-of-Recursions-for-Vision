#!/usr/bin/env python
"""Our own model on the codes of a fine-tuned S2L2A tokenizer: does S' gain, and could a miss be the changed meaning of the codes? (`.venv`)

Our base learned what the released codes mean, and S' keeps the rows of the image codes frozen. So S' may read new codes badly although they carry
more. Without training, TRANSLATE THE TABLE: on the training crops, count which released code each new code replaces at the same position, and give the
new code the average of those codes' rows, weighted by the counts. A code never seen keeps its row. What the translation wins back of the stored
S''s loss is changed meaning that a table can repair; what is left is not.

    harm --new42 T --new43 T   the rise of the stored S''s map loss at L3 on the new codes, with the released table and with the translated one (card)
    moved --new T              how far the codes moved, and how much of it one renaming explains (CPU)
    base --new T --out DIR     S''s base with the translated table, ready for --init-from (CPU)
    pilot                      the stored S' on renamed released codes, with both tables: needs no new tokenizer (card)
    check                      the checks below; K2 and K6 use the card
    T: (views, 196) codes in the 5% root's row order.

CHECKS, each with a control that must fail
K1  a planted renaming is one to one, and renaming twice gives the released codes back (control: a many-to-one map)
K2  the loss through this file is verify_mm5b_specialist's on the same crops (control: the next crops)
K3  the one-to-one map found from the codes recovers a planted renaming (control: tokens drawn at random)
K4  the translation leaves the table as it is on the released codes, bit for bit, and undoes a planted renaming for every code seen
    (control: a table translated from shuffled pairs)
K5  every branch of the verdict (control: a wrong bar)
K6  on the stored S', a planted renaming (codes swapped with any other code) does harm, and the translated table takes it away (control: the table from shuffled pairs)
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(Path(__file__).resolve().parent)]

OUT = Path(os.environ.get("S2OURS_OUT", "/data/enric/reports/paper_c/s2_tokenizer/ours"))
TOK = Path("/data/enric/data/mm5b_r5/mm5b/tok")                    # S''s root, read only
S2 = "S2L2A_tok224"
LEVELS = (8, 8, 8, 6, 5)                                           # terratorch's FSQ of the image tokenizers; ids by cumprod
BASIS = np.cumprod((1,) + LEVELS[:-1])
N = 15360
SEEDS, EVERY, BS = (42, 43), 7, 8                                  # every 7th selection crop: 256
LEAST = 0.022                                                      # nats: the gap between the two seeds of S' in selection loss
BAR = 1.0                                                          # points of mIoU at L3
now = lambda: time.strftime("%Y-%m-%d %H:%M:%S")
CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def put(p: Path, d) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(d, indent=1, default=lambda x: x.item()))
    os.replace(t, p)


# ------------------------------------------------------------------------------------------------- renamings
def digits(c):
    return (np.asarray(c)[..., None] // BASIS) % np.array(LEVELS)


def steps(a, b):
    """How far two codes lie apart: the sum over the five digits of the levels between them."""
    return np.abs(digits(a) - digits(b)).sum(-1)


def neighbours(seed: int) -> np.ndarray:
    """Disjoint pairs of codes one step apart, in random order: the pilot's swaps."""
    g = np.random.default_rng(seed)
    free, out, dg = np.ones(N, bool), [], digits(np.arange(N))
    for c in g.permutation(N):
        if not free[c]:
            continue
        for j in g.permutation(10):
            d, s = j // 2, 1 if j % 2 else -1
            if 0 <= dg[c, d] + s < LEVELS[d] and free[c + s * BASIS[d]]:
                e = c + s * BASIS[d]
                free[c] = free[e] = False
                out.append((c, e))
                break
    return np.array(out)[g.permutation(len(out))]


def anywhere(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(N).reshape(-1, 2)


def renaming(pairs, n: int) -> np.ndarray:
    m = np.arange(N)
    p = np.asarray(pairs[:n], np.int64).reshape(-1, 2)
    m[p[:, 0]], m[p[:, 1]] = p[:, 1], p[:, 0]
    return m


def one_to_one(m) -> bool:
    return bool(np.array_equal(np.sort(m), np.arange(N)))


def best_map(old, new):
    """A one-to-one map of the codes that explains many tokens, built greedily from the most frequent (old, new) pairs, and the share it explains.
    It is a lower bound: the best one-to-one map explains at least as much."""
    a, b = np.ravel(old).astype(np.int64), np.ravel(new).astype(np.int64)
    p, n = np.unique(a * N + b, return_counts=True)
    p = p[np.argsort(-n, kind="stable")]
    m, free = np.full(N, -1), np.ones(N, bool)
    for x, y in zip((p // N).tolist(), (p % N).tolist()):
        if m[x] < 0 and free[y]:
            m[x], free[y] = y, False
    m[m < 0] = np.flatnonzero(free)
    return m, float((m[a] == b).mean())


def translated(table, old, new):
    """table: (N, d) rows of the released codes. Row c of the result: the mean of the rows of the released codes that c replaces, by count."""
    import torch
    a, b = np.ravel(old).astype(np.int64), np.ravel(new).astype(np.int64)
    p, n = np.unique(b * N + a, return_counts=True)
    c, was = torch.from_numpy(p // N), torch.from_numpy(p % N)
    tot = np.bincount(b, minlength=N)
    w = torch.from_numpy(n / tot[p // N]).double()
    out = torch.zeros(N, table.shape[1], dtype=torch.float64)
    for i in range(0, len(p), 65536):                               # in pieces: shuffled pairs are millions of rows
        k = slice(i, i + 65536)
        out.index_add_(0, c[k], w[k, None] * table[was[k]].double())
    out = out.to(table.dtype)
    seen = torch.from_numpy(tot > 0)
    out[~seen] = table[~seen]
    return out, seen


def train_codes(t, v=None) -> np.ndarray:
    import pandas as pd
    v = pd.read_parquet(TOK / "views.parquet") if v is None else v
    return np.asarray(t[v[(v.split == "train") & (v.k == 0)].view.to_numpy()])           # the upright training crops: 2 million codes


def how_far(old, new) -> dict:
    a, b = np.ravel(old).astype(np.int64), np.ravel(new).astype(np.int64)
    st = steps(a, b)
    ch = st > 0
    m, sh = best_map(a, b)
    return {"tokens": len(a), "changed": float(ch.mean()), "steps_of_a_changed_token": float(st[ch].mean()) if ch.any() else 0.0,
            "one_step": float((st[ch] == 1).mean()) if ch.any() else None, "unchanged_share_if_not_renamed": float((~ch).mean()),
            "explained_by_one_renaming_at_least": sh, "codes_that_renaming_moves": float((m != np.arange(N)).mean())}


# ----------------------------------------------------------------------------------- the stored S', untrained
class Reader:
    """S' as stored, its map loss at L3 (format "3", empty cells ignored) on selection crops, with any codes in place of the released ones."""

    def __init__(self, seed: int, device: str = "cpu", threads: int = 4):
        import torch
        import consistency_step6_read as R
        from eo.data import mm5b_dataset as MD
        torch.set_num_threads(threads)
        with contextlib.redirect_stdout(sys.stderr):
            self.model, self.ck = R.load_model(f"s5_{seed}")
            from eo.data import map_vocab as MV
            lay = MV.for_total(R.VOCAB)
            spec = MD.MM5BSpec(split="val", root=R.ROOT, base_vocab=lay.base_vocab, map_layout=lay.name, fmt="3")
            self.ds = MD.MM5BDataset(spec, max_length=MD.length_of("3"), seed=42, void="ignored")
        self.dev, self.model = device, self.model.float().to(device)
        e = self.model.get_input_embeddings()                       # eo.finetune.lora.SplitEmbedding: `old` holds the base's frozen rows
        if e.old.requires_grad or self.model.get_output_embeddings()._emb is not e:
            raise SystemExit("the image codes' rows are not frozen, or the output table is another one")
        self.table = e.old.data
        self.views = self.ds.views.view.to_numpy()
        self.scene = self.ds.views.scene.to_numpy()
        self.old = np.load(TOK / S2 / "tokens.npy", mmap_mode="r")
        self.off = int(self.ds[0]["input_ids"][1]) - int(self.old[self.views[0]][0])
        if self.off + N > len(self.table):
            raise SystemExit("the image codes are not among the frozen rows")
        self.released = self.table[self.off:self.off + N].clone()

    def put_table(self, rows=None) -> None:
        self.table[self.off:self.off + N] = self.released if rows is None else rows.to(self.dev)

    def loss(self, codes, rows) -> np.ndarray:
        """(crops, 2): the summed loss and the number of map codes scored."""
        import torch
        out = []
        for j in range(0, len(rows), BS):
            it = [self.ds[int(i)] for i in rows[j:j + BS]]
            ids = torch.stack([x["input_ids"] for x in it]).clone()
            lab = torch.stack([x["labels"] for x in it])
            for r, i in enumerate(rows[j:j + BS]):
                v = self.views[i]
                was = torch.from_numpy(np.asarray(self.old[v]).astype(np.int64))
                off = ids[r, 1:197] - was
                if int(off.min()) != self.off or int(off.max()) != self.off:
                    raise SystemExit("the image block is not where this file expects it")
                ids[r, 1:197] = off + torch.from_numpy(np.asarray(codes[v]).astype(np.int64))
            with torch.no_grad():
                o = self.model(input_ids=ids.to(self.dev), attention_mask=torch.stack([x["attention_mask"] for x in it]).to(self.dev),
                               position_ids=torch.stack([x["position_ids"] for x in it]).to(self.dev)).logits[:, 198:394].float()
            y = lab[:, 199:395].to(self.dev)
            ce = torch.nn.functional.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1), ignore_index=-100, reduction="none").view(y.shape)
            out.append(np.stack([ce.sum(1).cpu().numpy(), (y != -100).sum(1).cpu().numpy()], 1))
        return np.concatenate(out)


def some(n: int, every: int = EVERY) -> np.ndarray:
    return np.arange(0, n, every)


def mean(x) -> float:
    return float(x[:, 0].sum() / x[:, 1].sum())


def gap(a, b, scene, boot: int = 10000) -> list:
    """a - b with the 95% interval over the selection scenes."""
    s = np.unique(scene, return_inverse=True)[1]
    S = s.max() + 1
    A, B = (np.stack([np.bincount(s, x[:, k], S) for k in (0, 1)], 1) for x in (a, b))
    W = np.random.default_rng(0).multinomial(S, np.ones(S) / S, boot)
    d = (W @ A[:, 0]) / (W @ A[:, 1]) - (W @ B[:, 0]) / (W @ B[:, 1])
    return [mean(a) - mean(b), *map(float, np.quantile(d, (.025, .975)))]


# --------------------------------------------------------------------------------------------------- the rule
def verdict(d: dict, translated_: bool, left: bool, memorised: bool, bar: float = BAR) -> dict:
    """d: new codes minus S' at L3 on test, points: {mean, lo, hi, seeds: [s42, s43], seed_gaps}. translated_: trained with the translated table;
    left: before training, the new codes still raised the loss with the table used; memorised: the tokenizer test's own flag."""
    near = "seed_gaps" in d and abs(d["mean"]) <= max(d["seed_gaps"])
    tail = f" New codes against S': {d['mean']:+.2f} points [{d['lo']:+.2f}, {d['hi']:+.2f}] (seeds {d['seeds'][0]:+.2f}, {d['seeds'][1]:+.2f}{', about a seed gap' if near else ''})."
    how = " once the codes are translated" if translated_ else ""
    mem = " The tokenizer memorised its training crops, which are also our model's." if memorised else ""
    may = " Before training they still read worse than the old ones, so a changed meaning may be the reason." if left else ""
    out = lambda o, t: {"outcome": o, "text": t + tail}
    if d["mean"] >= bar and d["lo"] > 0 and min(d["seeds"]) > 0:
        return out("gain", f"A gain of at least {bar:g} point on average{how}, without a new base. A sign on two seeds, not a finding.{mem}")
    if d["hi"] < 0:
        return out("lower", f"Our model scores lower with the new codes{how}.{may}{mem}")
    if memorised:
        return out("not settled (memorised)", f"Not settled: a gain of {bar:g} point was not shown.{mem}{may}")
    if left:
        return out("not settled (meaning)", f"Not settled: a gain of {bar:g} point was not shown.{may}")
    if d["hi"] < bar:
        return out("no gain", f"Our model gains less than {bar:g} point{how}. A changed meaning is an unlikely reason: before training the new codes read about as well as the old ones.")
    return out("not settled", f"Not settled: a gain of {bar:g} point was not shown, and the interval does not rule it out.")


# --------------------------------------------------------------------------------------------------- commands
def cmd_pilot(a) -> int:
    done = OUT / "pilot"
    arms = {"released codes": None}
    near, far = neighbours(0), anywhere(0)
    for q in (0.05, 0.1, 0.25, 0.5, 1.0):
        arms[f"one step apart, {q:g} of the pairs"] = renaming(near, int(round(q * len(near))))
    for q in (0.05, 0.25, 1.0):
        arms[f"anywhere, {q:g} of the pairs"] = renaming(far, int(round(q * len(far))))
    old = np.load(TOK / S2 / "tokens.npy", mmap_mode="r")
    res = {}
    for s in SEEDS:
        R = None
        for name, m in list(arms.items()) + [("another crop's codes", "roll")]:
            f = done / f"s{s}_{hashlib.md5(name.encode()).hexdigest()[:8]}.npy"
            if not f.exists():
                R = R or Reader(s, card(a))
                rows = some(len(R.views), a.every)
                use = {}
                for k, i in enumerate(rows):
                    v = R.views[i]
                    src = R.views[rows[(k + len(rows) // 2) % len(rows)]] if isinstance(m, str) else v
                    use[v] = old[src] if m is None or isinstance(m, str) else m[old[src]]
                t = time.time()
                x = R.loss(use, rows)
                if isinstance(m, np.ndarray):                       # the same codes with the translated table
                    R.put_table(translated(R.released.cpu(), train_codes(old), m[train_codes(old).astype(np.int64)])[0])
                    np.save(f.with_name("t" + f.name), R.loss(use, rows))
                    R.put_table()
                f.parent.mkdir(parents=True, exist_ok=True)
                np.save(f, x)
                np.save(done / "scene.npy", R.scene[rows].astype(str)), np.save(done / "views.npy", R.views[rows])
                print(now(), s, name, round(mean(x), 4), f"{time.time() - t:.0f} s", flush=True)
            res[s, name] = np.load(f)
    scene, views = np.load(done / "scene.npy"), np.load(done / "views.npy")
    rec = {"written": now(), "code": CODE, "crops": len(views), "arms": {}}
    for name, m in list(arms.items()) + [("another crop's codes", None)]:
        r = {str(s): [mean(res[s, name]), *gap(res[s, name], res[s, "released codes"], scene)] for s in SEEDS}
        if isinstance(m, np.ndarray):
            r["tokens_renamed"] = float((m[old[views]] != old[views]).mean())
            r["translated"] = {str(s): gap(np.load(done / f"ts{s}_{hashlib.md5(name.encode()).hexdigest()[:8]}.npy"), res[s, "released codes"], scene) for s in SEEDS}
        rec["arms"][name] = r
    put(OUT / "pilot.json", rec)
    print(json.dumps(rec, indent=1))
    return 0


def cmd_moved(a) -> int:
    import pandas as pd
    v = pd.read_parquet(TOK / "views.parquet")
    old, new = (np.load(p, mmap_mode="r") for p in (TOK / S2 / "tokens.npy", a.new))
    rec = {"written": now(), "code": CODE, "new": str(a.new)}
    for sp in ("train", "val"):
        w = v[(v.split == sp) & (v.k == 0)].view.to_numpy()
        rec[sp] = how_far(old[w], new[w])
    put(Path(a.new).parent / "moved.json", rec)
    print(json.dumps(rec, indent=1))
    return 0


def moved_rule(x: dict, y: dict, scene) -> dict:
    """x, y: {seed: (crops, 2)} on the new and on the released codes. The rise of the loss, the mean of the seeds, over the selection scenes."""
    s = np.unique(scene, return_inverse=True)[1]
    W = np.random.default_rng(0).multinomial(s.max() + 1, np.ones(s.max() + 1) / (s.max() + 1), 10000)
    tot = lambda z: np.stack([np.bincount(s, z[:, k], s.max() + 1) for k in (0, 1)], 1)
    r = lambda z: (W @ tot(z)[:, 0]) / (W @ tot(z)[:, 1])
    m = float(np.mean([mean(x[k]) - mean(y[k]) for k in x]))
    lo, hi = np.quantile(np.mean([r(x[k]) - r(y[k]) for k in x], 0), (.025, .975))
    return {"rise": m, "lo": float(lo), "hi": float(hi), "moved": bool(m >= LEAST and lo > 0)}


def harms(new: dict, every: int, device: str) -> tuple:
    """Each seed's stored S' on its own new codes: the loss with the released table, with the translated one, and on the released codes."""
    old, x, y, z = np.load(TOK / S2 / "tokens.npy", mmap_mode="r"), {}, {}, {}
    for s in SEEDS:
        R = Reader(s, device)
        rows = some(len(R.views), every)
        t, seen = translated(R.released.cpu(), train_codes(old), train_codes(new[s]))
        y[s], x[s] = R.loss(old, rows), R.loss(new[s], rows)
        R.put_table(t)
        z[s] = R.loss(new[s], rows)
        print(now(), s, "released", round(mean(y[s]), 4), "new", round(mean(x[s]), 4), "new, translated", round(mean(z[s]), 4), "codes seen", int(seen.sum()), flush=True)
        scene = R.scene[rows]
        del R
    return x, y, z, scene


def choose(rise: dict, rise_t: dict) -> dict:
    """The table to train with, and what is left: decided on selection crops, before any training."""
    use = rise["moved"] and rise_t["rise"] < rise["rise"]
    return {"meaning_moved": rise["moved"], "use_translated": bool(use), "left": bool((rise_t if use else rise)["moved"])}


def cmd_harm(a) -> int:
    new = {s: np.load(p, mmap_mode="r") for s, p in zip(SEEDS, (a.new42, a.new43))}
    x, y, z, scene = harms(new, a.every, card(a))
    r, t = moved_rule(x, y, scene), moved_rule(z, y, scene)
    rec = {"written": now(), "code": CODE, "new": [a.new42, a.new43], "crops": len(scene), "released_table": r, "translated_table": t, **choose(r, t),
           "loss": {str(s): {"released codes": mean(y[s]), "new codes": mean(x[s]), "new codes, translated": mean(z[s])} for s in SEEDS}}
    put(OUT / "harm.json", rec)
    print(json.dumps(rec, indent=1))
    return 0


def cmd_base(a) -> int:
    """S''s base with the rows of the image codes translated: the same files, every other tensor bit for bit."""
    import torch
    from safetensors.torch import load_file, save_file
    from eo.finetune.init import verify_extension
    import consistency_step6_read as R6
    dst = Path(a.out)
    if dst.exists():
        raise SystemExit(f"{dst} exists")
    off, old = Reader(42).off, np.load(TOK / S2 / "tokens.npy", mmap_mode="r")
    t = load_file(R6.BASE / "model.safetensors")
    k = "model.embed_tokens.weight"
    was = t[k].clone()
    rows, seen = translated(was[off:off + N], train_codes(old), train_codes(np.load(a.new, mmap_mode="r")))
    t[k][off:off + N] = rows
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.mkdir(parents=True)
    save_file(t, tmp / "model.safetensors", metadata={"format": "pt"})
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for n in ("config.json", "generation_config.json"):
        (tmp / n).write_bytes((R6.BASE / n).read_bytes())
    e = json.loads((R6.BASE / "extension.json").read_text())
    e["translated_table"] = {"from_weights_sha256": e["weights_sha256"], "new_codes": str(a.new), "new_codes_sha256": sha(a.new), "rows": [off, off + N],
                             "codes_seen": int(seen.sum()), "rows_changed": int((rows != was[off:off + N]).any(1).sum()), "code": CODE, "written": now()}
    e["weights_sha256"] = sha(tmp / "model.safetensors")
    put(tmp / "extension.json", e)
    verify_extension(tmp, t[k].shape[0])
    b = load_file(tmp / "model.safetensors")
    ref = load_file(R6.BASE / "model.safetensors")
    keep = torch.ones(len(was), dtype=torch.bool)
    keep[off:off + N] = False
    if set(b) != set(ref) or any(not torch.equal(b[n], ref[n]) for n in ref if n != k) or not torch.equal(b[k][keep], ref[k][keep]):
        raise SystemExit("a tensor other than the image codes' rows changed")
    tmp.rename(dst)
    print(json.dumps(e["translated_table"], indent=1))
    return 0


def card(a) -> str:
    import torch
    if a.on == "cpu":
        return "cpu"
    g = torch.cuda.get_device_name(0)
    if a.on not in g:
        raise SystemExit(f"expected {a.on}, got {g}")
    return "cuda"


# ---------------------------------------------------------------------------------------------------- checks
def cmd_check(a) -> int:
    old = np.load(TOK / S2 / "tokens.npy", mmap_mode="r")
    some_old = np.asarray(old[::40]).astype(np.int64)
    rec, ok = {}, lambda c: bool(c)

    def k1():
        r = {}
        for name, p in (("near", neighbours(0)), ("anywhere", anywhere(0))):
            m = renaming(p, len(p))
            r[name] = {"pairs": len(p), "one_to_one": one_to_one(m), "twice_is_released": bool((m[m[some_old]] == some_old).all()),
                       "steps": float(steps(p[:, 0], p[:, 1]).mean())}
        c = renaming(neighbours(0), 5)
        c[7] = c[8]
        r["control_refused"] = not one_to_one(c)
        r["ok"] = all(r[k]["one_to_one"] and r[k]["twice_is_released"] for k in ("near", "anywhere")) and r["near"]["steps"] == 1 and r["control_refused"]
        return r

    def k2():
        sys.path.insert(1, str(REPO / "eo" / "scripts"))
        import verify_mm5b_specialist as VS
        R = Reader(42, card(a))
        rows = np.arange(0, 8)
        x = R.loss(old, rows)
        items = [R.ds[i] for i in range(8)]
        for it in items:                                            # its loss also scores the map's closing token: leave that out, as here
            it["labels"] = it["labels"].clone()
            it["labels"][395:] = -100
        want = VS._map_ce(R.model.cpu(), items)
        R.model.to(R.dev)
        nxt = mean(R.loss(old, np.arange(8, 16)))
        return {"here": mean(x), "there": want, "next_crops": nxt, "ok": abs(mean(x) - want) < 1e-3 and abs(nxt - want) > 1e-3}

    def k3():
        m = renaming(neighbours(3), 3000)
        g = np.random.default_rng(0)
        noisy = np.where(g.random(some_old.shape) < .1, g.integers(0, N, some_old.shape), m[some_old])
        got, sh = best_map(some_old, noisy)
        n = np.bincount(some_old.ravel(), minlength=N)
        right = float(((got == m) * n).sum() / n.sum())
        _, rnd = best_map(some_old, g.integers(0, N, some_old.shape))
        return {"tokens_under_a_right_name": right, "explained": sh, "control_random_explained": rnd, "ok": right > .95 and .88 < sh < .96 and rnd < .5}

    def planted(share: float = 0.0, m=None):
        m = renaming(neighbours(9), 2500) if m is None else m
        new = m[np.asarray(old).astype(np.int64)]
        if share:
            g = np.random.default_rng(5)
            new = np.where(g.random(new.shape) < share, renaming(neighbours(11), 7000)[new], new)
        return m, new

    def shuffled(new):
        return np.random.default_rng(6).permutation(train_codes(new).ravel())

    def k4():
        import torch
        from safetensors import safe_open
        import consistency_step6_read as R6
        with safe_open(R6.BASE / "model.safetensors", "pt") as f:
            tab = f.get_tensor("model.embed_tokens.weight")[:N].clone()                 # any rows will do here
        same, seen = translated(tab, train_codes(old), train_codes(old))
        m, new = planted()
        t, seen2 = translated(tab, train_codes(old), train_codes(new))
        w = seen2.numpy()                                                                # new code m[c] must hold c's row; m undoes itself
        right = bool(torch.equal(t[w], tab[torch.from_numpy(m)][w]))
        c, _ = translated(tab, train_codes(old), shuffled(new))
        off = float((c[w] != tab[torch.from_numpy(m)][w]).any(1).double().mean())
        val = np.unique(np.asarray(old[some(len(old), 97)]))
        return {"identity": bool(torch.equal(same, tab)), "codes_seen": int(seen.sum()), "planted_undone": right, "control_rows_wrong": off,
                "codes_of_other_crops_seen": float(seen.numpy()[val].mean()), "ok": bool(torch.equal(same, tab)) and right and off > .99}

    def k5():
        d = lambda m, lo, hi, s, g=(.1, .2): {"mean": m, "lo": lo, "hi": hi, "seeds": s, "seed_gaps": g}
        yes, low, split, wide, none = d(2, .5, 3.5, [1, 3]), d(-2, -3, -1, [-1, -3]), d(1.2, .1, 2.3, [2.6, -.2]), d(.5, -.6, 1.6, [.4, .6]), d(.1, -.7, .9, [0, .2])
        cases = [("gain", yes, 1, 0, 0), ("gain", yes, 1, 1, 1), ("lower", low, 1, 0, 0), ("lower", low, 0, 1, 1), ("not settled", split, 1, 0, 0), ("not settled", wide, 1, 0, 0),
                 ("no gain", none, 1, 0, 0), ("no gain", none, 0, 0, 0), ("not settled (meaning)", none, 1, 1, 0), ("not settled (meaning)", wide, 1, 1, 0),
                 ("not settled (memorised)", none, 1, 0, 1), ("not settled (memorised)", wide, 1, 1, 1)]
        got = [verdict(x, bool(t), bool(l), bool(q)) for _, x, t, l, q in cases]
        gap_said = ["about a seed gap" in verdict({**yes, "seed_gaps": [.1, g]}, True, False, False)["text"] for g in (2.5, .5)]
        wrong = verdict(yes, True, False, False, bar=3.0)["outcome"]
        r = lambda v, mv: {"rise": v, "moved": mv}
        ch = [choose(r(.3, True), r(.01, False)), choose(r(.3, True), r(.1, True)), choose(r(.3, True), r(.4, True)), choose(r(.01, False), r(.005, False))]
        table = [(c["use_translated"], c["left"]) for c in ch] == [(True, False), (True, True), (False, True), (False, False)]
        return {"cases": len(cases), "outcomes": sorted({g["outcome"] for g in got}), "control_wrong_bar": wrong, "seed_gap_said": gap_said, "table_choice": table,
                "ok": all(w[0] == g["outcome"] for w, g in zip(cases, got)) and wrong != "gain" and gap_said == [True, False] and table}

    def k6():
        out = {}
        far, near = renaming(anywhere(9), N // 8), None             # a quarter of the pairs; swaps one step apart are too mild to test with (printed)
        for name, share, m in (("a quarter of the codes swapped with any other", 0.0, far), ("the same, and 5% of the tokens moved a step at random", 0.05, far),
                               ("swaps one step apart, a third of the codes", 0.0, near)):
            _, new = planted(share, m)
            R = Reader(42, card(a))
            rows = some(len(R.views), a.every)
            tab = R.released.cpu()
            base, bad = mean(R.loss(old, rows)), mean(R.loss(new, rows))
            R.put_table(translated(tab, train_codes(old), train_codes(new))[0])
            good = mean(R.loss(new, rows))
            R.put_table(translated(tab, train_codes(old), shuffled(new))[0])
            ctrl = mean(R.loss(new, rows))
            out[name] = {"released": base, "renamed": bad, "translated": good, "control_shuffled_pairs": ctrl}
            del R
        p = out["a quarter of the codes swapped with any other"]
        out["ok"] = p["renamed"] - p["released"] > LEAST and abs(p["translated"] - p["released"]) < .005 and p["control_shuffled_pairs"] - p["released"] > LEAST
        return out

    for k, f in (("K1", k1), ("K2", k2), ("K3", k3), ("K4", k4), ("K5", k5), ("K6", k6)):
        if not a.only or k in a.only.split(","):
            rec[k] = f()
            print(now(), k, "PASS" if rec[k]["ok"] else "FAIL", json.dumps(rec[k], default=lambda x: x.item()), flush=True)
    good, f = all(ok(r["ok"]) for r in rec.values()), OUT / "check.json"
    had = json.loads(f.read_text()) if f.exists() else {}
    if had.get("code") == CODE and had.get("every") == a.every:     # checks add up only on one version of this file
        rec = {**had["checks"], **rec}
    put(f, {"written": now(), "code": CODE, "every": a.every, "ok": set(rec) == {f"K{i}" for i in range(1, 7)} and all(bool(r["ok"]) for r in rec.values()), "checks": rec})
    return 0 if good else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n, f in (("pilot", cmd_pilot), ("moved", cmd_moved), ("harm", cmd_harm), ("base", cmd_base), ("check", cmd_check)):
        p = sub.add_parser(n)
        p.set_defaults(f=f)
        p.add_argument("--every", type=int, default=EVERY)
        p.add_argument("--on", default="TITAN X", help="cpu, or the card's name")
        if n in ("moved", "base"):
            p.add_argument("--new", required=True)
        if n == "base":
            p.add_argument("--out", required=True)
        if n == "harm":
            p.add_argument("--new42", required=True), p.add_argument("--new43", required=True)
        if n == "check":
            p.add_argument("--only", default="")
    a = ap.parse_args()
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
