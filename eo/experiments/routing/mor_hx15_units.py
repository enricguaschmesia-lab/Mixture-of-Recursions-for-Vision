#!/usr/bin/env python
"""The two GPU units that the reader of the 1.5-pass budget needs (MoR analyses, 2026-12-23; written before any run at 1.5). `.venv`, fp32.

    probs    python mor_hx15_units.py probs --config C --run-dir D --ckpts 2891,2910,... --out DIR [--sets ...] [--limit N]
             Every body position's token kind, the token the router reads there, its row, the router's depth and the gap between its two
             highest probabilities, one <set>_<update>.npz per set and save (mor_hx15_read.py's format). The router reads the first layer's
             output, before any repeated pass, so the forward stops there. --verify N: on N micro-batches the full forward takes the same depths.
    shuffle  python mor_hx15_units.py shuffle --config C --run-dir D --ckpt 3300 --out DIR [--sets ...] [--limit N]
             The loss per row under the router's own depths; the same depths handed back through the override (own2: must equal own); the body
             positions' depths shuffled within each micro-batch among all body positions (shuf0..2, the number of tokens at each depth exactly
             kept); and shuffled within each token kind (kind0). Everything that is not body keeps its depth.
    read     python mor_hx15_units.py read --s42 DIR --s43 DIR --out FILE       the rule of the quality test, on both seeds
    selftest python mor_hx15_units.py selftest [--config C --run-dir D --ckpt N]    planted cases; with a run, also through its model on the CPU

Sets: e1 (the 4,416 held-out image rows, loader batches of 4), pastis, cloudsen12, kurosiwo (their map cells); for `probs` also ben, the 4,000
BigEarthNet validation rows, of which only the label tokens are kept (kind BEN, which no other set holds): the image kinds are read on the same
rows as before.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
for p in (REPO, REPO / "eo/scripts", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))
from mor_hx15_read import KINDS  # noqa: E402

E1_CFG = "eo_terramesh/arm_b10ctrxnc_vanilla"
SETS = ("e1", "pastis", "cloudsen12", "kurosiwo")
MAPS = SETS[1:]
PROB_SETS = SETS + ("ben",)
PASSES = ("own", "own2", "shuf0", "shuf1", "shuf2", "kind0")
BAR, DRAWS = 0.005, 2000
MARGIN = 1e-5       # the override lifts the assigned depth's logit by this so that no tie can flip it, which moves the gate a little; its
#                     default, 1e-4, moved A-s42's own loss by 2e-6 (a row by 1.4e-5). `full` refuses a depth not taken. The all-depth-loss
#                     runs (HX, HX0, L15) have no gate, so there it changes nothing.
SAME, SAME_ROW = 1e-6, 1e-5
KEYS = ("input_ids", "attention_mask", "position_ids", "labels", "modality_ids")


# ================================================================================================ the depths
def shuffled(depth: np.ndarray, kind: np.ndarray, rng, within: bool = False) -> np.ndarray:
    """depth (B, L) 1..Nr, kind (B, L) index into KINDS or -1: the body positions' depths permuted; the rest as they were."""
    out = depth.copy()
    for k in (range(len(KINDS)) if within else (None,)):
        m = (kind >= 0) if k is None else (kind == k)
        out[m] = rng.permutation(depth[m])
    return same_counts(depth, out, kind)


def same_counts(a: np.ndarray, b: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """b, refused unless it has a's number of body positions at each depth and a's depth everywhere else."""
    m = kind >= 0
    n = int(max(a.max(), b.max())) + 1
    if not np.array_equal(np.bincount(a[m], minlength=n), np.bincount(b[m], minlength=n)):
        raise ValueError("the shuffle changed the number of body positions at a depth")
    if not np.array_equal(a[~m], b[~m]):
        raise ValueError("the shuffle moved a position that is not body")
    return b


# ================================================================================================ the model and the rows
class Stop(Exception):
    pass


class Unit:
    def __init__(self, config: str, run_dir: Path, ckpt: int, limit: int = 0, device: str | None = None):
        import torch
        from eo.eval import teacher_forced as TF
        from eo.routing import mx_classes as MX
        from eo.scripts.eval_forgetting import build_temporal
        self.torch, self.TF, self.MX = torch, TF, MX
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.config, self.run_dir, self.ckpt, self.limit = config, Path(run_dir), int(ckpt), limit
        torch.manual_seed(42)
        self.model, self.mcfg, self.loaded = build_temporal(config, str(self.run_dir / f"checkpoint-{ckpt}"), device=self.dev)
        self.model.float().eval()
        self.layer = TF.find_mor_layers(self.model)[0]
        if not hasattr(self.layer, "mor_router"):
            raise SystemExit(f"{config} has no learned router")
        self.ov = TF.install_override(self.model, "router")
        self.ov.MARGIN = MARGIN
        self.key = MX.MixKey(85680)
        lut = np.full(len(MX.CLASSES) + 1, -1)                       # class index -> KINDS index; the last entry is class -1
        for i, k in enumerate(KINDS):
            lut[MX.CLASS_INDEX[k]] = i
        self.lut, self._sets = lut, None

    def batches(self, s: str):
        """The set's micro-batches in order."""
        if s == "e1":
            from eo.generate import conditional as G
            _, cfg = G.build_model(E1_CFG, None, device="cpu")
            _, dl = self.TF.eval_loader(cfg, num_workers=4)     # always 4: a row's modality order depends on the number of workers
            it = iter(dl)
        else:
            if self._sets is None:
                from eo.data import thread1_mix as TM
                from verify_mor_mx_eval import compose_cfg
                self._sets = TM.build_eval(compose_cfg(self.config, ["thread1.replay.record=null"]))
            ds = self._sets[s]
            it = ({k: ds[i][k] for k in KEYS} for i in range(len(ds)))
        for i, b in enumerate(it):
            if self.limit and i >= self.limit:
                return
            yield {k: b[k] for k in KEYS}

    def kinds(self, mb) -> np.ndarray:
        """(B, L): the token kind that each position predicts, index into KINDS; -1 where it is not body."""
        return self.lut[self.key.position_class(mb["input_ids"], mb["modality_ids"], mb["attention_mask"]).numpy()]

    def forward(self, mb):
        return self.model.model(**{k: mb[k].to(self.dev) for k in ("input_ids", "attention_mask", "position_ids")}).last_hidden_state

    def router(self, mb):
        """(depth, gap) of every position from the router alone: the forward ends when the router has answered."""
        torch, got = self.torch, {}

        def hook(_m, _i, w):
            got["w"] = w.detach()
            raise Stop
        h = self.layer.mor_router.register_forward_hook(hook)
        try:
            self.forward(mb)
        except Stop:
            pass
        finally:
            h.remove()
        p = torch.softmax(got["w"].float(), -1)
        top = torch.topk(p, 2, dim=-1).values
        d = torch.topk(p, 1, dim=-1, sorted=False).indices[..., 0] + 1        # the layer's own top-1
        return d.cpu().numpy().astype(np.int8), (top[..., 0] - top[..., 1]).cpu().numpy().astype(np.float32)

    def losses(self, mb, s: str, hid):
        """(per-row sum of the loss over the set's scored tokens, their number)."""
        torch = self.torch
        F = torch.nn.functional
        lab, mods = mb["labels"][:, 1:], mb["modality_ids"][:, 1:]
        ok = (lab != -100) & (mods > 0) if s == "e1" else (lab != -100) & (mods == 10)
        r, t = torch.nonzero(ok, as_tuple=True)
        h, y = hid[r.to(self.dev), t.to(self.dev)], lab[r, t].to(self.dev)
        ce = torch.cat([F.cross_entropy(self.model.lm_head(h[k:k + 2048]).float(), y[k:k + 2048], reduction="none") for k in range(0, len(y), 2048)])
        return (np.bincount(r.numpy(), ce.double().cpu().numpy(), minlength=len(lab)), np.bincount(r.numpy(), minlength=len(lab)))

    def full(self, mb, s, assign=None):
        """A whole forward: (row sums, row counts, the depths taken)."""
        got = {}
        h = self.layer.register_forward_hook(lambda _m, _i, o: got.__setitem__("d", (o.token_expert_indices.detach() + 1).cpu().numpy().astype(np.int8)))
        try:
            if assign is None:
                self.ov.mode = "router"
            else:
                self.ov.mode = "assign"
                self.ov.set_assignment(assign.astype(np.int64))
            with self.torch.no_grad():
                hid = self.forward(mb)
        finally:
            h.remove()
            self.ov.mode = "router"
        if assign is not None and not np.array_equal(got["d"], assign):
            raise SystemExit("the model did not take the assigned depths")
        if s not in SETS:                                    # ben: only the depths are read
            return None, None, got["d"]
        with self.torch.no_grad():
            return (*self.losses(mb, s, hid), got["d"])

    def meta(self) -> dict:
        t = self.torch
        return {"config": self.config, "run_dir": str(self.run_dir), "checkpoint": self.ckpt, "loaded": str(self.loaded), "torch": t.__version__,
                "card": t.cuda.get_device_name(0) if self.dev == "cuda" else "cpu", "limit": self.limit, "time": time.strftime("%Y-%m-%d %H:%M:%S")}


# ================================================================================================ probs
def probs_set(u: Unit, s: str, verify: int = 0):
    out, row, bad = {k: [] for k in ("kind", "code", "row", "depth", "gap")}, 0, 0
    with u.torch.no_grad():
        for i, mb in enumerate(u.batches(s)):
            k, (d, g) = u.kinds(mb), u.router(mb)
            m = k >= 0 if s != "ben" else k == KINDS.index("BEN")
            if i < verify:
                full = u.full(mb, s)[2]
                bad += int((full != d)[mb["attention_mask"].numpy().astype(bool)].sum())
            r = np.broadcast_to(np.arange(len(k))[:, None] + row, k.shape)
            for n, v, t in (("kind", k, np.int8), ("code", mb["input_ids"].numpy(), np.int32), ("row", r, np.int32), ("depth", d, np.int8), ("gap", g, np.float32)):
                out[n].append(v[m].astype(t))
            row += len(k)
    if bad:
        raise SystemExit(f"{s}: the full forward took another depth at {bad} positions")
    return {n: np.concatenate(v) for n, v in out.items()}, row


def cmd_probs(a) -> int:
    a.out.mkdir(parents=True, exist_ok=True)
    for ck in (int(x) for x in a.ckpts.split(",")):
        todo = [s for s in a.sets.split(",") if not (a.out / f"{s}_{ck}.npz").exists()]
        if not todo:
            print("done already:", ck)
            continue
        u, t0, done = Unit(a.config, a.run_dir, ck, a.limit), time.time(), {}
        for s in todo:
            z, rows = probs_set(u, s, a.verify)
            np.savez_compressed(a.out / f".{s}_{ck}.tmp.npz", **z)
            (a.out / f".{s}_{ck}.tmp.npz").rename(a.out / f"{s}_{ck}.npz")
            done[s] = {"rows": rows, "positions": int(len(z["kind"])), "shares": [round(float((z["depth"] == d).mean()), 4) for d in range(1, 4)]}
            print(ck, s, done[s], f"{time.time() - t0:.0f} s", flush=True)
        p = a.out / f"meta_{ck}.json"
        old = json.loads(p.read_text())["sets"] if p.exists() else {}
        p.write_text(json.dumps({**u.meta(), "verified_microbatches": a.verify, "sets": {**old, **done}}, indent=1))
        del u
    return 0


# ================================================================================================ shuffle
def shuffle_set(u: Unit, s: str) -> dict:
    ce, n, counts = {p: [] for p in PASSES}, [], np.zeros(4, np.int64)
    with u.torch.no_grad():
        for i, mb in enumerate(u.batches(s)):
            k = u.kinds(mb)
            c, m, d = u.full(mb, s)
            ce["own"].append(c)
            n.append(m)
            counts += np.bincount(d[k >= 0], minlength=4)
            for p in PASSES[1:]:
                kind = p.startswith("kind")                                  # the draw's seed is the pass's last digit (the plan: 0, 1, 2)
                x = d if p == "own2" else shuffled(d, k, np.random.default_rng([int(p[-1]), SETS.index(s), i, int(kind)]), within=kind)
                ce[p].append(u.full(mb, s, x)[0])
    return {**{p: np.concatenate(v) for p, v in ce.items()}, "n": np.concatenate(n), "counts": counts[1:]}


def row_gap(z: dict, a: str, b: str) -> float:
    """The largest difference in a row's mean loss between two passes."""
    m = z["n"] > 0
    return float((np.abs(z[a] - z[b])[m] / z["n"][m]).max())


def set_gap(z: dict, a: str, b: str) -> float:
    return float(abs((z[a] - z[b]).sum()) / z["n"].sum())


def handed_back(z: dict) -> bool:
    """The plan's check: the router's own depths through the override give its own loss to 1e-6 (and no row moves by more than 1e-5)."""
    return set_gap(z, "own", "own2") <= SAME and row_gap(z, "own", "own2") <= SAME_ROW


def cmd_shuffle(a) -> int:
    a.out.mkdir(parents=True, exist_ok=True)
    u = None
    for s in a.sets.split(","):
        f = a.out / f"shuffle_{s}.npz"
        if f.exists():
            print("done already:", s)
            continue
        u, t0 = u or Unit(a.config, a.run_dir, a.ckpt, a.limit), time.time()
        z = shuffle_set(u, s)
        if not handed_back(z):
            raise SystemExit(f"{s}: the router's own depths through the override give another loss (set {set_gap(z, 'own', 'own2'):.1e}, row {row_gap(z, 'own', 'own2'):.1e})")
        np.savez_compressed(a.out / f".shuffle_{s}.tmp.npz", **z)
        (a.out / f".shuffle_{s}.tmp.npz").rename(f)
        meta = {**u.meta(), "set": s, "rows": int(len(z["n"])), "tokens": int(z["n"].sum()), "own2_minus_own": set_gap(z, "own", "own2"), "own2_minus_own_max": row_gap(z, "own", "own2"), "margin": MARGIN, "shuf0_minus_own_max": row_gap(z, "own", "shuf0"),
                "body_positions_by_depth": z["counts"].tolist(), "loss": {p: float(z[p].sum() / z["n"].sum()) for p in PASSES}, "seconds": round(time.time() - t0)}
        f.with_suffix(".json").write_text(json.dumps(meta, indent=1))
        print(s, meta["loss"], meta["seconds"], "s", flush=True)
    return 0


# ================================================================================================ read
def differences(Z: dict, base: tuple, seed: int) -> dict:
    """own minus the mean of `base`, in nats a token (negative: own is better), on E1 and on map3, with a 95% row bootstrap."""
    rng, B, M = np.random.default_rng(seed), {}, {}
    for s in SETS:
        z = Z[s]
        x, n = z["own"] - np.mean([z[p] for p in base], 0), z["n"].astype(np.float64)
        w = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), DRAWS).astype(np.float64)
        B[s], M[s] = (w @ x) / (w @ n), x.sum() / n.sum()
    B["map3"], M["map3"] = np.mean([B[s] for s in MAPS], 0), np.mean([M[s] for s in MAPS])
    return {k: {"mean": round(float(M[k]), 6), "lo": round(float(np.percentile(B[k], 2.5)), 6), "hi": round(float(np.percentile(B[k], 97.5)), 6)} for k in (*SETS, "map3")}


def verdict(a: dict, b: dict) -> str:
    """The rule, from both seeds' own-minus-shuffle: it can rule routing out, never in."""
    if all(x[m]["lo"] > -BAR for x in (a, b) for m in ("e1", "map3")):
        return "ruled out"
    if any(all(x[m]["mean"] <= -BAR and x[m]["hi"] < 0 for x in (a, b)) for m in ("e1", "map3")):
        return "not ruled out"
    return "not resolved"


TEXT = {"ruled out": "Routing buys less than 0.005 nats, even on weights adapted to it. The random twin is not trained.",
        "not ruled out": "No claim: the weights learned under their own routing. It only licenses training the random twin, with a go.",
        "not resolved": "Not resolved; the intervals are given. The random twin is not trained without a go."}


def cmd_read(a) -> int:
    res = {}
    for i, (s, d) in enumerate((("42", a.s42), ("43", a.s43))):
        Z = {k: dict(np.load(d / f"shuffle_{k}.npz")) for k in SETS}
        for k in SETS:
            m = json.loads((d / f"shuffle_{k}.json").read_text())
            if m["limit"]:
                raise SystemExit(f"{d}/{k}: a partial unit")
        res[s] = {"own_minus_shuffle": differences(Z, ("shuf0", "shuf1", "shuf2"), 42 + i), "own_minus_shuffle_within_kind": differences(Z, ("kind0",), 142 + i),
                  "loss": {k: float(Z[k]["own"].sum() / Z[k]["n"].sum()) for k in SETS}}
    res["verdict"] = verdict(res["42"]["own_minus_shuffle"], res["43"]["own_minus_shuffle"])
    res["text"] = TEXT[res["verdict"]]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(res["verdict"], "|", res["text"])
    return 0


# ================================================================================================ the planted cases
def selftest(a) -> int:
    n, bad = 0, []

    def ck(what, got, want=True):
        nonlocal n
        n += 1
        ok = got == want
        print("ok   " if ok else "FAIL ", what, "" if ok else f"got {got}, want {want}")
        if not ok:
            bad.append(what)

    def refused(f):
        try:
            f()
            return False
        except (ValueError, SystemExit):
            return True
    g = np.random.default_rng(0)
    kind = g.integers(-1, len(KINDS), (4, 300))
    d = g.integers(1, 4, (4, 300)).astype(np.int8)
    x, y = shuffled(d, kind, np.random.default_rng(1)), shuffled(d, kind, np.random.default_rng(1), within=True)
    ck("shuffle: it moves depths", bool((x != d).mean() > .3))
    ck("shuffle: the rest keeps its depth", np.array_equal(x[kind < 0], d[kind < 0]))
    ck("shuffle: counts kept in the micro-batch, not in a kind", (np.array_equal(np.bincount(x[kind >= 0]), np.bincount(d[kind >= 0])),
                                                                  all(np.array_equal(np.bincount(x[kind == k], minlength=4), np.bincount(d[kind == k], minlength=4)) for k in range(10))), (True, False))
    ck("within kinds: counts kept in every kind", all(np.array_equal(np.bincount(y[kind == k], minlength=4), np.bincount(d[kind == k], minlength=4)) for k in range(10)))
    ck("shuffle: all at two changes nothing", np.array_equal(shuffled(np.full_like(d, 2), kind, g), np.full_like(d, 2)))
    z = x.copy(); z[tuple(np.argwhere((kind >= 0) & (z == 1))[0])] = 2
    ck("control: one depth changed is refused", refused(lambda: same_counts(d, z, kind)))
    z = d.copy(); q = tuple(np.argwhere(kind < 0)[0]); z[q] = z[q] % 3 + 1
    ck("control: a moved delimiter is refused", refused(lambda: same_counts(d, z, kind)))

    def plant(gain, noise=.01, seed=0):
        """Rows whose own loss is lower than the shuffle's by `gain` nats a token (a dict: by set)."""
        q, Z = np.random.default_rng(seed), {}
        for s in SETS:
            r, c = 4000, 200
            b = 5 + q.normal(0, .4, r)
            sh = {p: c * (b + q.normal(0, noise, r)) for p in ("shuf0", "shuf1", "shuf2", "kind0")}
            Z[s] = {**sh, "own": c * (b - (gain if np.isscalar(gain) else gain.get(s, 0.)) + q.normal(0, noise, r)), "n": np.full(r, c)}
        return differences(Z, ("shuf0", "shuf1", "shuf2"), seed)
    zero, good, wide, img, edge = plant(0.), plant(.008, seed=1), plant(.004, noise=.6, seed=2), plant({"e1": .008}, seed=3), plant(.004, seed=4)
    ck("read: a planted gain comes back, with its sign", abs(good["e1"]["mean"] + .008) < 1e-3 and abs(good["map3"]["mean"] + .008) < 1e-3)
    for w, p, q in (("ruled out", zero, zero), ("ruled out", edge, edge), ("not ruled out", good, good), ("not ruled out", img, img), ("not resolved", good, zero),
                    ("not resolved", wide, wide), ("not resolved", img, plant({"cloudsen12": .03}, seed=5))):
        ck(f"read: {w}", verdict(p, q), w)
    ck("read: own worse than the shuffle is ruled out", verdict(plant(-.01, seed=6), plant(-.01, seed=7)), "ruled out")
    at = {m: {"mean": -.006, "lo": -BAR, "hi": .001} for m in ("e1", "map3")}
    ck("read: an interval that touches -0.005 does not rule out", verdict(at, at), "not resolved")
    if a.run_dir:
        model_test(a, ck, refused)
    print(f"selftest {n - len(bad)}/{n}", "PASS" if not bad else "FAIL")
    return 1 if bad else 0


def model_test(a, ck, refused):
    """Through a real model on the CPU: a planted router whose depth is a known function of the token it reads and of the kind it predicts."""
    u = Unit(a.config, a.run_dir, a.ckpt, limit=2, device="cpu")
    torch = u.torch
    real = u.layer.mor_router.inner
    rule = lambda code, k: (code + 2 * k) % 3 + 1                                      # noqa: E731  depth 1..3
    gapw = 2.0
    want_gap = float(np.exp(gapw) - 1) / float(np.exp(gapw) + 2)

    class Planted(torch.nn.Module):
        def forward(self, x):
            w = torch.zeros(*x.shape[:2], 3)
            w.scatter_(-1, torch.as_tensor(self.d.astype(np.int64) - 1)[..., None], gapw)
            return w
    pl = Planted()

    class Hooked:
        """batches whose planted depths are set just before each forward"""
        def __enter__(self):
            u.layer.mor_router.inner = pl
            self.b = u.batches
            u.batches = lambda s: (self.put(mb) for mb in self.b(s))
            return self

        def put(self, mb):
            pl.d = rule(mb["input_ids"].numpy(), u.kinds(mb))
            return mb

        def __exit__(self, *_):
            u.layer.mor_router.inner, u.batches = real, self.b
    with Hooked():
        for s in ("e1", "pastis", "ben"):
            z, rows = probs_set(u, s, verify=2)
            ck(f"model, {s}: every planted depth comes back at its own code and kind", len(z["kind"]) > (100 if s == "ben" else 1000) and np.array_equal(z["depth"], rule(z["code"].astype(np.int64), z["kind"].astype(np.int64))))
            ck(f"model, {s}: control: codes shifted by one position do not match", np.array_equal(z["depth"][1:], rule(z["code"][:-1].astype(np.int64), z["kind"][1:].astype(np.int64))), False)
            ck(f"model, {s}: the planted gap comes back", float(np.abs(z["gap"] - want_gap).max()) < 1e-5)
            ck(f"model, {s}: rows", (rows > 0, int(z["row"].max()) + 1), (True, rows))
            ck(f"model, {s}: label tokens only in ben, and nothing else there", (KINDS.index("BEN") in z["kind"], len(set(z["kind"].tolist())) == 1 or s != "ben"), (s == "ben", True))
        q = shuffle_set(u, "pastis")
        ck("model: own depths through the override give the same loss", handed_back(q))
        ck("model: a shuffle of mixed depths changes the loss", row_gap(q, "own", "shuf0") > 1e-3)
        u.ov.MARGIN = .1
        gated = str(u.layer.cfg.mor.token.get("gating", "weighted")) == "weighted"      # A; the all-depth-loss runs have no gate
        w = shuffle_set(u, "pastis")
        if gated:
            ck("model (gated): control: a margin of 0.1 fails that check", handed_back(w), False)
        else:
            ck("model (no gate): the margin has no effect at all", row_gap(w, "own", "own2"), 0.0)
        u.ov.MARGIN = MARGIN
        pl2 = Planted(); u.layer.mor_router.inner = pl2
        ok = []
        for mb in (list(u.batches("pastis"))[:1]):
            pl2.d = np.full(mb["input_ids"].shape, 2)
            d = u.full(mb, "pastis")[2]
            e = u.full(mb, "pastis", shuffled(d, u.kinds(mb), np.random.default_rng(0)))[0]
            ok.append(np.array_equal(u.full(mb, "pastis", d)[0], e))            # both through the override: a gated model feels its margin
            ck("model: control: depths the model does not take are noticed", refused(lambda: u.full(mb, "pastis", np.full(d.shape, 0))))
        ck("model: all at two, a shuffle changes nothing", all(ok))
    z, _ = probs_set(u, "pastis", verify=2)
    ck("model: the real router, stopped early, gives the full forward's depths", len(z["kind"]) > 1000)


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("probs", "shuffle", "selftest"):
        p = sp.add_parser(c)
        need = c != "selftest"
        p.add_argument("--config", required=need)
        p.add_argument("--run-dir", type=Path, required=need, default=None)
        p.add_argument("--sets", default=",".join(PROB_SETS if c == "probs" else SETS))
        p.add_argument("--limit", type=int, default=0, help="micro-batches a set (a trial; `read` refuses it)")
        if c == "probs":
            p.add_argument("--ckpts", required=True)
            p.add_argument("--verify", type=int, default=2)
        else:
            p.add_argument("--ckpt", type=int, default=3300)
        if need:
            p.add_argument("--out", type=Path, required=True)
    r = sp.add_parser("read")
    for k in ("s42", "s43", "out"):
        r.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args()
    return {"probs": cmd_probs, "shuffle": cmd_shuffle, "read": cmd_read, "selftest": selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
