#!/usr/bin/env python
"""Paper C, cross-task consistency, Step 3b on TerraMind-B at its strongest: radar as pixels, one token at a time.

The first test (consistency_step3b_tm.py, 22 Dec) ran TerraMind as released: radar tokens, each output written in one
step, top-p 0.8. Here each output takes 196 steps, at two samplers: `p08` (T 1, top-p 0.8, released) and `t1` (T 1, no
top-p, M1''s own). Rows, orders, samples, decoder, floor, formula and M1''s stored read are the first test's, whose code
is imported and never edited. The rule is OUT/rule.md; `generate`, `decode` and `read` refuse without its rule.sha256.

  ! terratorch 1.2.11 cannot generate with decoding_steps > 1: TerraMindGeneration.forward passes
    num_tokens=sum(tokens_per_target) and GenerationSampler.generate prefers it to the schedule's, so the first step
    writes the whole output and the second, left with none, raises. `one_by_one` passes None instead; the gate checks every
    step, with terratorch's own call as the control that must fail.
  ! It also gives the LAST output no encoder embedding (cond_modalities=output_modalities[:-1]), so that output's later
    steps never read its earlier tokens. `build` asks for a third output (EXTRA), which gives the second its embedding,
    and then drops the third; the gate checks that the second output's first step is unchanged by this.

    mor    python consistency_step3b_tm2.py gate --setting p08|t1 --order A|B [--cpu --rows 2 --chunk 28]
    mor    python consistency_step3b_tm2.py gate-released [--cpu --rows 2]      (terratorch's own 196 "steps")
    mor    python consistency_step3b_tm2.py sort-test                           (top-p's sort on this card, against the CPU)
    mor    python consistency_step3b_tm2.py generate --setting S --order O --sample J [--smoke]
    mor    python consistency_step3b_tm2.py decode --setting S --unit U         (GTX Titan X, the first test's decode)
    .venv  python consistency_step3b_tm2.py selftest | read
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[2], HERE.parents[1], HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import consistency_step3b as S3  # noqa: E402  (imported, never edited)
import consistency_step3b_tm as T1  # noqa: E402  (imported, never edited)

OUT = Path(os.environ.get("CONSISTENCY_STEP3B_TM2_OUT", "/data/enric/reports/paper_c/consistency/step3b_tm2"))
FIRST = Path("/data/enric/reports/paper_c/consistency/step3b_tm")          # the first test: its floor gate and read
SETTINGS = {"p08": 0.8, "t1": 0.0}                                         # top-p; 0 turns it off in terratorch
SID = {"p08": 1, "t1": 2}
ORDERS, K, BATCH, N_TOK = T1.ORDERS, T1.K, T1.BATCH, 196
STEPS = N_TOK
SEED = 20261223
IN_KEY = "untok_sen1rtc@224"
EXTRA = "DEM"                                                              # never written: see the second warning above
GEN_GPU = "TITAN V"


def require_rule() -> str:
    f, g = OUT / "rule.md", OUT / "rule.sha256"
    if not (f.exists() and g.exists()):
        raise SystemExit(f"refused: {f} and {g} do not both exist (the rule is not accepted yet)")
    h = S3.sha256(f)
    if g.read_text().split()[:1] != [h]:
        raise SystemExit(f"refused: {f} differs from its recorded hash")
    return h


def me() -> str:
    return S3.sha256(Path(__file__))


def ok_file(p: Path) -> bool:
    return p.exists() and bool(json.loads(p.read_text()).get("ok"))


def draw_seed(setting: str, order: str, sample: int, b: int) -> int:
    """The seed forward() draws; step i of the 392 then uses it + i."""
    s = (((SEED * 10 + SID[setting]) * 10 + T1.ORD[order]) * 10 + sample) * 1000 + b
    return random.Random(s).randint(-(2 ** 31), 2 ** 31 - 1)


# ====================================================================================== TerraMind (mor)
class Weights(logging.Handler):
    """Collects terratorch's warnings about weights it could not load."""

    def __init__(self):
        super().__init__()
        self.bad = []

    def emit(self, r):
        s = r.getMessage()
        if "random initialization" in s or "skipping weights" in s:
            self.bad.append(s)


def build(setting: str, order: str, dev: str, released: bool = False, chunk: int = 1):
    """-> (model, output keys, captured tokens). TerraMind's own decode is skipped."""
    import torch
    from terratorch.registry import FULL_MODEL_REGISTRY
    import terratorch.models.backbones.terramind.model.terramind_register as R
    torch.set_float32_matmul_precision("highest")
    h, want = Weights(), list(ORDERS[order])
    R.logger.addHandler(h)
    m = FULL_MODEL_REGISTRY.build(T1.MODEL, modalities=["S1RTC"], output_modalities=want + ([] if released else [EXTRA]), pretrained=True,
                                  standardize=False).to(dev).eval()
    if h.bad:
        raise SystemExit(f"weights not loaded: {h.bad[:3]}")
    R.checkpoint_filter_fn_generate({}, m)                                     # control: an empty checkpoint must be caught
    R.logger.removeHandler(h)
    if not any("encoder_embeddings" in s and "sen1rtc" in s for s in h.bad):
        raise SystemExit("the weight check does not see a missing pixel embedding")
    keys = list(m.output_modalities)[:2]
    if not released:
        extra = m.output_modalities[2]
        m.output_modalities = keys
        del m.tokenizer[extra]
        if keys[1] not in m.encoder_embeddings or extra in m.encoder_embeddings:
            raise SystemExit("the second output has no encoder embedding, or the dropped one has")
    if [m.output_mod_name_mapping[k] for k in keys] != want or m.mod_name_mapping["S1RTC"] != IN_KEY:
        raise SystemExit(f"keys {keys}, input {m.mod_name_mapping['S1RTC']}")
    if (m.temps, m.top_p, m.top_k, m.decoding_steps) != (1.0, 0.8, 0, 1):
        raise SystemExit("TerraMind's sampler is not at its released settings before the change")
    m.top_p, m.decoding_steps = SETTINGS[setting], STEPS // chunk
    if not released:
        one_by_one(m)
    if IN_KEY in m.tokenizer:
        raise SystemExit("the pixel input has a tokenizer")
    cap = {}
    for k in m.tokenizer.keys():
        def grab(tok, *a, _k=k, **kw):
            cap[_k] = tok.detach().cpu()
            return torch.zeros(tok.shape[0], 1, 1, 1)

        def refuse(*a, _k=k, **kw):
            raise SystemExit(f"{_k}: a tokenizer encoded something; the input is pixels")
        m.tokenizer[k].decode_tokens, m.tokenizer[k].encode = grab, refuse
    return m, keys, cap


def one_by_one(m) -> None:
    """Give every step its own token count from the schedule, not terratorch's total."""
    orig = m.sampler.generate

    def generate(*a, num_tokens=None, **kw):
        return orig(*a, num_tokens=None, **kw)
    m.sampler.generate = generate


def pixels(rows):
    """TerraMind's S1RTC input: our contract's crop, NaN fill and standardization, whose statistics are its own."""
    import torch
    DE = S3.dec_module()
    from terramesh_tok import preprocess as P
    import tm_compare_eval as TM
    TM.check_stats()
    return torch.cat([P.prepare(a, "S1RTC", device="cpu")[0] for a in DE.D.read_rasters("S1RTC", rows, "clean")])


class Trace:
    """Every step's target, tokens written and tokens seen. On `probe`, also the logits' response to changed inputs at
    chosen steps, and whether each draw lies in the top-p 0.8 set. Probes use a fixed seed, and every step re-seeds
    itself, so they do not touch the samples."""

    def __init__(self, m, keys, probe: bool = False, chunk: int = 1):
        self.s, self.k1, self.k2, self.probe = m.sampler, keys[0], keys[1], probe
        self.steps, self.diff, self.mass, self._on, self._vis = [], {}, [], False, None
        self.chunk, self.first2 = chunk, None
        n_out = STEPS // chunk
        enc, step, draw = self.s.forward_mask_encoder_generation, self.s.roar_step_batched, self.s.sample_tokens

        def enc2(d):
            r = enc(d)
            if self._on:
                self._vis = sorted({int(x) for x in (~r[2]).reshape(r[2].shape[0], -1).sum(1)})
            return r

        def step2(d, target, n, *a, **kw):
            i = len(self.steps)
            if self.probe and i in (n_out // 2, n_out, n_out + n_out // 2):
                self.compare(i, i % n_out == 0, d, target)
            before = d[target]["input_mask"].clone()
            self._on = True
            r = step(d, target, n, *a, **kw)
            self._on = False
            now = r[target]["input_mask"]
            new = (before & ~now).sum(1)
            if int((~before & now).sum()):
                raise SystemExit("a written token was hidden again")
            self.steps.append((target, self._vis, sorted({int(x) for x in new}), int((~now).sum(1).min())))
            return r

        def draw2(logits, *a, **kw):
            if not (self.probe and self._on):
                return draw(logits, *a, **kw)
            p = logits.float().softmax(-1)                                     # before the filter, which edits in place
            tok, q = draw(logits, *a, **kw)
            mine = p.gather(1, tok[:, None])
            self.mass += (p * (p > mine)).sum(1).cpu().tolist()                # probability ranked above the draw
            return tok, q
        self.s.forward_mask_encoder_generation, self.s.roar_step_batched, self.s.sample_tokens = enc2, step2, draw2

    def compare(self, i, fresh, d, target):
        import torch

        def logits(change=None):
            x = {k: {q: (v.clone() if hasattr(v, "clone") else v) for q, v in z.items()} for k, z in d.items()}
            if change:
                change(x)
            return self.s.forward_enc_dec_roar_batched(x, target, 1, seed=1)[0].float()

        def roll(k):
            def f(x):
                x[k]["tensor"] = x[k]["tensor"].roll(1, 0)
            return f

        def hide(x):
            x[self.k1]["input_mask"] = torch.ones_like(x[self.k1]["input_mask"])

        def hide_roll(x):
            hide(x)
            roll(self.k1)(x)

        def gap(a, b):
            return float((a - b).abs().flatten(1).amax(1).min()), float((a - b).abs().max())
        with torch.no_grad():
            base = logits()
            r = {"same": gap(base, logits()), "pixels": gap(base, logits(roll(IN_KEY)))}
            if not fresh:
                r["own written tokens"] = gap(base, logits(roll(target)))
            if target == self.k2:
                r["first output"] = gap(base, logits(roll(self.k1)))
                r["hidden first output"] = gap(logits(hide), logits(hide_roll))
                if fresh:                                                      # as terratorch builds it: no embedding
                    emb = self.s.model.encoder_embeddings
                    kept = emb[target]
                    del emb[target]
                    r["first step without the added embedding"] = gap(base, logits())
                    emb[target] = kept
        self.diff[str(i)] = r

    def one_at_a_time(self) -> bool:
        c = self.chunk
        want = [(k, [N_TOK * (1 + b) + i], [c], i + c) for b, k in enumerate((self.k1, self.k2)) for i in range(0, N_TOK, c)]
        return self.steps == want


def run_batch(m, x, seed: int):
    """One forward with a set seed: forward() draws its seed from Python's random."""
    import torch
    keep = random.randint
    random.randint = lambda *_: seed
    try:
        with torch.no_grad():
            m(x)
    finally:
        random.randint = keep


def on_card(a) -> tuple:
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    if a.cpu:
        return "cpu", "cpu"
    if torch.cuda.device_count() != 1 or GEN_GPU not in torch.cuda.get_device_name(0):
        raise SystemExit(f"expected exactly one {GEN_GPU!r}")
    return "cuda:0", torch.cuda.get_device_name(0)


def cmd_gate(a) -> int:
    """Wiring, stepping and sampling only; no E, R or accuracy is computed here."""
    dev, gpu = on_card(a)
    rows = T1.rows_of(True)[:a.rows]                                           # 3b's smoke rows, none of the test's
    t0 = time.time()
    x = pixels(rows)
    m, keys, cap = build(a.setting, a.order, dev, chunk=a.chunk)
    tr = Trace(m, keys, probe=True, chunk=a.chunk)
    t1 = time.time()
    run_batch(m, x.to(dev), draw_seed(a.setting, a.order, 9, 0))               # sample 9: a seed the test never uses
    secs = time.time() - t1
    same = max(v["same"][1] for v in tr.diff.values())
    hid = max(v["hidden first output"][1] for v in tr.diff.values() if "hidden first output" in v)
    least = {q: min(v[q][0] for v in tr.diff.values() if q in v) for q in ("pixels", "own written tokens", "first output")}
    added = max(v["first step without the added embedding"][1] for v in tr.diff.values() if "first step without the added embedding" in v)
    mass, floor = np.array(tr.mass), max(1e-2, 100 * same)
    out_p = float((mass > 0.8 + 1e-4).mean())
    checks = {f"{2 * N_TOK // a.chunk} steps of {a.chunk} token(s), each seeing all earlier ones": tr.one_at_a_time(),
              "the added embedding leaves the second output's first step unchanged": added <= max(1e-3, 10 * same),
              **{f"another row's {q} change the logits": v > floor for q, v in least.items()},
              "control: a hidden first output does not": hid <= max(1e-3, 10 * same),
              ("draws fall outside the top-p 0.8 set" if a.setting == "t1" else "no draw outside the top-p 0.8 set"):
                  (out_p > 0.02 if a.setting == "t1" else out_p == 0.0),
              "both outputs captured": all(cap[k].numel() == len(rows) * N_TOK for k in keys)}
    ok = all(checks.values())
    S3.dump(OUT / f"gate_{a.setting}_{a.order}{'_cpu' if a.cpu else ''}{f'_chunk{a.chunk}' if a.chunk > 1 else ''}.json",
            {"ok": ok, "checks": checks, "chunk": a.chunk, "probes": tr.diff, "draws": len(mass), "share_outside_top_p": out_p,
             "steps_head": tr.steps[:3], "steps_tail": tr.steps[-2:], "n_steps": len(tr.steps), "rows": rows.tolist(),
             "gpu": gpu, "seconds_generate_with_probes": secs, "seconds": time.time() - t0, "made": S3.now(), "code_sha256": me()})
    for k, v in checks.items():
        print("PASS" if v else "FAIL", k)
    print(json.dumps({"probes": tr.diff, "outside": out_p, "steps": tr.steps[:2], "seconds": secs}), flush=True)
    return 0 if ok else 1


def cmd_gate_released(a) -> int:
    """The control: terratorch's own call with 196 steps must fail the stepping check."""
    dev, gpu = on_card(a)
    rows = T1.rows_of(True)[:a.rows]
    x = pixels(rows)
    m, keys, _ = build("p08", "A", dev, released=True)
    tr = Trace(m, keys)
    err = None
    try:
        run_batch(m, x.to(dev), draw_seed("p08", "A", 9, 0))
    except (RuntimeError, IndexError, ValueError) as e:                        # an empty step may also raise
        err = f"{type(e).__name__}: {e}"[:300]
    wrote_all = bool(tr.steps) and tr.steps[0][2] == [N_TOK]
    ok = not tr.one_at_a_time() and wrote_all
    S3.dump(OUT / f"gate_released{'_cpu' if a.cpu else ''}.json",
            {"ok": ok, "first_step": tr.steps[:1], "second_step": tr.steps[1:2], "n_steps": len(tr.steps), "error": err,
             "gpu": gpu, "made": S3.now(), "code_sha256": me()})
    print("PASS" if ok else "FAIL", "control: terratorch's own call writes the whole output in step 1:", tr.steps[:2], err)
    return 0 if ok else 1


def cmd_sort_test(a) -> int:
    """top-p sorts 15,360-way logits. The TITAN V deadlocks on a larger top-k, so test this sort alone, under timeout."""
    import torch
    dev, gpu = on_card(argparse.Namespace(cpu=False))
    bad, g = 0, torch.Generator().manual_seed(0)
    for i in range(3000):
        x = torch.randn(BATCH, 15360, generator=g) * 3
        v, ix = torch.sort(x.to(dev), dim=1, descending=True)
        back = torch.argsort(ix, dim=-1)
        if i % 100 == 0:
            bad += int(not torch.equal(v.cpu(), torch.sort(x, dim=1, descending=True)[0])) + int(
                not torch.equal(torch.gather(v, 1, back).cpu(), x))
    S3.dump(OUT / "sort_test.json", {"ok": bad == 0, "bad": bad, "sorts": 3000, "gpu": gpu, "made": S3.now(), "code_sha256": me()})
    print("PASS" if bad == 0 else "FAIL", "3,000 sorts,", bad, "differ from the CPU")
    return int(bad > 0)


def cmd_generate(a) -> int:
    rule = require_rule()
    dev, gpu = on_card(argparse.Namespace(cpu=False))
    dst = OUT / a.setting / ("smoke" if a.smoke else "") / "gen" / f"{a.order}_{a.sample}.npz"
    if dst.exists():
        print(f"{dst}: done already")
        return 0
    need = [f"gate_{a.setting}_{a.order}", "gate_released", "sort_test"]
    if not all(ok_file(OUT / f"{g}.json") for g in need):
        raise SystemExit(f"generation needs {need} to have passed on this card")
    rows = T1.rows_of(a.smoke)
    t0 = time.time()
    x = pixels(rows)
    m, keys, cap = build(a.setting, a.order, dev)
    codes = {k: [] for k in keys}
    for b, i in enumerate(range(0, len(rows), BATCH)):
        tr = Trace(m, keys) if b == 0 else tr
        tr.steps.clear()
        cap.clear()
        run_batch(m, x[i:i + BATCH].to(dev), draw_seed(a.setting, a.order, a.sample, b))
        if not tr.one_at_a_time():
            raise SystemExit(f"batch {b} was not written one token at a time: {tr.steps[:2]}")
        for k in keys:
            codes[k].append(cap[k].numpy().reshape(-1, N_TOK).astype(np.uint16))
        print(f"{S3.now()} batch {b + 1}: {time.time() - t0:.0f} s", flush=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, rows=rows, codes1=np.concatenate(codes[keys[0]]), codes2=np.concatenate(codes[keys[1]]), order=a.order,
             sample=a.sample, setting=a.setting, top_p=SETTINGS[a.setting], steps=STEPS, batch=BATCH, gpu=gpu,
             rule_sha256=rule, code_sha256=me())
    os.replace(tmp, dst)
    print(f"{S3.now()} generated {a.setting}/{dst.name}: {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
    return 0


def cmd_decode(a) -> int:
    """The first test's decode, unchanged, pointed at this test's tokens and rule."""
    if a.unit.replace("smoke_", "").startswith("floor"):
        raise SystemExit("the floor is 3b's stored one; the first test's floor gate reproduced it exactly")
    T1.OUT, T1.require_rule = OUT / a.setting, require_rule
    unit = a.unit.removeprefix("smoke_")
    if unit.startswith("A_S2L2A_"):
        keep_images(S3.dec_module(), OUT / a.setting / ("smoke" if unit != a.unit else "") / "img" / f"{unit}.npy")
    return T1.cmd_decode(a)


def keep_images(DE, dst: Path) -> None:
    """Also save the decoded 12-band images (z units, float16), for the average-of-samples reading, which this rule does
    not use. T1.cmd_decode gets the decoder's output untouched."""
    orig = DE.decode

    def decode(*x, **kw):
        out = orig(*x, **kw)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.npy")
        np.save(tmp, out.numpy().astype(np.float16))
        os.replace(tmp, dst)
        return out
    DE.decode = decode


# ====================================================================================== the read (.venv, CPU)
def side(v: dict) -> str:
    """A setting's reading from the first test's decide(): 'ours', 'terramind', 'neither' or 'none' (a control failed)."""
    return {0: "none", 1: "ours", 2: "ours", 3: "terramind"}.get(v["outcome"], "neither")


def combine(v: dict) -> tuple:
    """The rule. v: {setting: the first test's decide()}. -> (outcome, words)."""
    s = {k: side(x) for k, x in v.items()}
    if "none" in s.values():
        return 0, "NO READING: " + "; ".join(f"{k}: {v[k]['verdict']}" for k in s if s[k] == "none")
    if set(s.values()) == {"ours"}:
        less = v["t1"]["less_accurate"]
        if less:
            return 2, "MORE CONSISTENT, LESS ACCURATE at equal sampling: no advantage (" + "; ".join(less) + ")"
        return 1, "ADVANTAGE: more consistent than TerraMind-B in both settings, not less accurate at equal sampling"
    if "terramind" in s.values():
        return 3, "TERRAMIND IS THE MORE CONSISTENT in " + ", ".join(k for k in s if s[k] == "terramind")
    if "ours" in s.values():
        return 4, "DEPENDS ON THE SAMPLING: M1' is ahead only in " + ", ".join(k for k in s if s[k] == "ours")
    meets = [k for k, x in v.items() if all(x["orders"][o]["terramind_meets_bar1"] for o in ORDERS)]
    if meets:
        return 5, "BOTH KEEP THEIR OUTPUTS CONSISTENT (TerraMind in " + ", ".join(meets) + "): not specific to our decoder"
    return 6, "UNDECIDED: no claim either way"


def spread(maps: np.ndarray, truth: np.ndarray) -> dict:
    """NDVI: a sample's MSE against the decoded true NDVI = its average prediction's error + its spread. Per row."""
    k = maps.shape[1]
    d = maps.astype(np.float64) - truth[:, None]
    var = d.var(1, ddof=1).mean((-2, -1)) if k > 1 else np.zeros(len(d))
    mse = (d ** 2).mean((1, -2, -1))
    return {"mse": mse, "spread": var, "average_prediction": mse - var}


def cmd_read(a) -> int:
    rule, code, t1_sha = require_rule(), me(), S3.sha256(Path(T1.__file__))
    st = json.loads((OUT / "selftest.json").read_text()) if (OUT / "selftest.json").exists() else {}
    gates = [OUT / f"gate_{s}_{o}.json" for s in SETTINGS for o in ORDERS] + [OUT / "gate_released.json", FIRST / "floor_gate.json"]
    miss = [str(g) for g in gates if not ok_file(g)]
    if miss or not st.get("ok") or st.get("code_sha256") != code:
        raise SystemExit(f"refusing to read: gates not passed: {miss}, or the selftest did not pass on this version")
    pub = T1.published()
    if not pub["ok"]:
        raise SystemExit("M1''s published R is not reproduced")
    rows = T1.rows_of(False)

    def get(d, u, ours=False):
        z = np.load(d / "dec" / f"{u}.npz")
        if not np.array_equal(z["rows"], rows) or T1.GPU not in str(z["gpu"]):
            raise SystemExit(f"{d}/{u}: other rows or another card")
        if not ours and (str(z["rule_sha256"]) != rule or str(z["code_sha256"]) != t1_sha):
            raise SystemExit(f"{d}/{u}: made under another rule or version")
        return z
    fl = {m: get(T1.M1, f"floor_{m}", True)["map"] for m in ("S2L2A", "NDVI")}
    em = {q: np.stack([get(T1.M1, f"{o}_{q}_{j}", True)["err"] for j in range(S3.K)], 1) for o, q in (("A", "S2L2A"), ("B", "NDVI"))}
    m1_nd = spread(np.stack([get(T1.M1, f"B_NDVI_{j}", True)["map"] for j in range(S3.K)], 1), fl["NDVI"])
    idx = S3.boot_idx(len(rows))
    per, extra, arrays = {}, {}, {}
    for s in SETTINGS:
        zs = {f"{o}_{q}": [get(OUT / s, f"{o}_{q}_{j}") for j in range(K)] for o in ORDERS for q in ORDERS[o]}
        maps, errs, fix = ({k: np.stack([z[q] for z in v], 1) for k, v in zs.items()} for q in ("map", "err", "err_fixed"))
        Et = S3.measure(fl["S2L2A"], fl["NDVI"], maps["A_S2L2A"], maps["A_NDVI"], maps["B_NDVI"], maps["B_S2L2A"],
                        S3.derange(len(rows)))
        et = {"S2L2A": errs["A_S2L2A"], "NDVI": errs["B_NDVI"], "S2L2A|fixed": fix["A_S2L2A"], "NDVI|fixed": fix["B_NDVI"]}
        per[s] = T1.decide(Et, T1.m1_E(), et, em)
        tm_nd = spread(maps["B_NDVI"], fl["NDVI"])
        full = S3.verdict(Et, errs)
        full["verdict"] = full["verdict"].replace("M1'", "TerraMind")
        extra[s] = {"terramind_under_3b": full, "err_means": {k: float(x.mean()) for k, x in errs.items()},
                    "ndvi_decomposition": {k: {"m1": float(m1_nd[k].mean()), "terramind": float(tm_nd[k].mean()),
                                               "ratio": S3.mse_ratio(m1_nd[k][:, None], tm_nd[k][:, None], idx)} for k in m1_nd}}
        arrays.update({f"{s}|{k}": x for k, x in Et.items()})
    out, words = combine(per)
    doc = {"outcome": out, "verdict": words, "settings": per, "beside": extra, "published_m1": pub,
           "first_test": json.loads((FIRST / "read.json").read_text())["verdict"], "rule_sha256": rule, "code_sha256": code, "made": S3.now()}
    np.savez(OUT / "read_E.npz", **arrays)
    S3.dump(OUT / "read.json", doc)

    def f3(x, k):
        return f"{x[k]:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}]"
    L = [f"Step 3b on TerraMind-B at its strongest ({doc['made']}): outcome {out}, {words}"]
    for s, v in per.items():
        L.append(f"== {s}: {side(v)}")
        for o, x in v["orders"].items():
            L.append(f"  order {o}: R TerraMind {f3(x['R_terramind'], 'R')}, M1' {f3(x['R_m1'], 'R')}; dR {f3(x['dR'], 'd')}; "
                     f"dE {f3(x['dE'], 'd')}; cross R {f3(x['cross'], 'R')}")
        L += [f"  M1' err / TerraMind err, {k}: {f3(y, 'ratio')}" for k, y in v["m1_err_over_terramind_err"].items()]
        L += [f"  scale, {k}: {f3(y, 'd')}" for k, y in v["scale"].items()]
        L += [f"  NDVI {k}: M1' {y['m1']:.4f}, TerraMind {y['terramind']:.4f}, ratio {f3(y['ratio'], 'ratio')}"
              for k, y in extra[s]["ndvi_decomposition"].items()]
        L.append(f"  TerraMind under 3b's rule: {extra[s]['terramind_under_3b']['verdict']}")
    (OUT / "read.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)
    return 0


def cmd_selftest(a) -> int:
    """Planted data for every outcome and control, through the first test's decide() and combine()."""
    n = 256

    def E(k, chain_a, chain_b, cross=0.2, chance=0.39, indep=0.2, seed=0, sd=0.01):
        r = np.random.default_rng([7, seed])

        def e(m, s=sd):
            return m + s * r.standard_normal((n, k))
        fl = 0.1 + 0.02 * np.random.default_rng(3).standard_normal(n)
        return {"floor": fl, "indep": e(indep, 0.01), "chance": e(chance, 0.01), "chain_A": e(chain_a), "chain_B": e(chain_b),
                "cross_A": e(cross, 0.01), "cross_B": e(cross, 0.01)}

    def errs(s2=1.0, nd=0.6, s2f=2.0, ndf=2.0, k=K, seed=0):
        r = np.random.default_rng([8, seed])
        return {q: v + 0.02 * r.standard_normal((n, k)) for q, v in (("S2L2A", s2), ("NDVI", nd), ("S2L2A|fixed", s2f), ("NDVI|fixed", ndf))}
    ours, eo_ = E(8, 0.105, 0.105, seed=1), errs(s2=0.98, nd=0.59, k=8, seed=1)
    far, near, tmw, mid = E(4, 0.14, 0.14), E(4, 0.105, 0.105, seed=2), E(4, 0.09, 0.09), E(4, 0.18, 0.105, seed=2)
    fine, sharp = errs(), errs(nd=0.5)
    # name -> ((E, err) at p08, (E, err) at t1, outcome)
    cases = {"1 ours ahead in both, level err": ((far, fine), (far, fine), 1),
             "1 the same, TerraMind more accurate at p08 only": ((far, sharp), (far, fine), 1),
             "2 TerraMind's NDVI more accurate at t1": ((far, fine), (far, sharp), 2),
             "2 TerraMind's S2L2A more accurate at t1, offset undone": ((far, fine), (far, errs(s2=1.4, s2f=0.8)), 2),
             "3 TerraMind ahead at t1, ours at p08": ((far, fine), (tmw, fine), 3),
             "3 TerraMind ahead at p08, neither at t1": ((tmw, fine), (near, fine), 3),
             "4 ours ahead at p08 only": ((far, fine), (near, fine), 4),
             "4 ours ahead at t1 only": ((near, fine), (far, fine), 4),
             "5 neither, TerraMind meets the bar at t1": ((mid, fine), (near, fine), 5),
             "6 neither, no bar met": ((mid, fine), (mid, fine), 6),
             "0 cross-sample pairs meet the bar at t1": ((far, fine), (E(4, 0.14, 0.14, cross=0.12), fine), 0),
             "0 chance not above separate at p08": ((E(4, 0.14, 0.14, chance=0.2), fine), (far, fine), 0),
             "0 separate not above the floor at t1": ((far, fine), (E(4, 0.14, 0.14, indep=0.1), fine), 0)}
    checks, got = {}, {}
    for name, (p, t, want) in cases.items():
        out, words = combine({s: T1.decide(e, ours, x, eo_, boot=400) for s, (e, x) in (("p08", p), ("t1", t))})
        checks[name], got[name] = out == want, {"outcome": out, "want": want, "verdict": words}
    seeds = sorted(draw_seed(s, o, j, b) for s in SETTINGS for o in ORDERS for j in (*range(K), 9) for b in range(n // BATCH))
    checks[f"{len(seeds)} draws of 392 step seeds never overlap"] = min(np.diff(seeds)) >= 2 * STEPS
    r = np.random.default_rng(5)
    truth = r.standard_normal((40, 32, 32)).astype(np.float32)
    s = spread(truth[:, None] + 0.3 + 0.5 * r.standard_normal((40, 4, 32, 32)).astype(np.float32), truth)
    checks["planted error 0.09 and spread 0.25 recovered"] = (abs(s["average_prediction"].mean() - 0.09) < 0.005
                                                              and abs(s["spread"].mean() - 0.25) < 0.005)
    fake = Trace.__new__(Trace)
    fake.k1, fake.k2, fake.chunk = "a", "b", 1
    good = [(k, [N_TOK * (1 + b) + i], [1], i + 1) for b, k in enumerate("ab") for i in range(STEPS)]
    for name, st, want in (("a true one-token trace passes", good, True), ("a whole output in step 1 fails", [("a", [196], [196], 196)] + good[1:], False),
                           ("an output that never reads itself fails", [(k, [N_TOK * 2] if k == "b" else v, n_, i) for k, v, n_, i in good], False),
                           ("a missing last step fails", good[:-1], False), ("the orders swapped fails", good[STEPS:] + good[:STEPS], False)):
        fake.steps = st
        checks[f"stepping check: {name}"] = fake.one_at_a_time() == want
    ok = all(checks.values())
    for k_, g in checks.items():
        print("PASS" if g else "FAIL", k_, "" if g else got.get(k_, ""))
    S3.dump(OUT / "selftest.json", {"ok": ok, "checks": checks, "cases": got, "made": S3.now(), "code_sha256": me()})
    return 0 if ok else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("selftest", "read", "sort-test"):
        sub.add_parser(name)
    for name in ("gate", "gate-released"):
        g = sub.add_parser(name)
        g.add_argument("--cpu", action="store_true")
        g.add_argument("--rows", type=int, default=8)
        if name == "gate":
            g.add_argument("--chunk", type=int, choices=(1, 28), default=1)      # 28: a coarse check for the CPU
            g.add_argument("--setting", choices=list(SETTINGS), required=True)
            g.add_argument("--order", choices=list(ORDERS), required=True)
    s = sub.add_parser("generate")
    s.add_argument("--setting", choices=list(SETTINGS), required=True)
    s.add_argument("--order", choices=list(ORDERS), required=True)
    s.add_argument("--sample", type=int, choices=range(K), required=True)
    s.add_argument("--smoke", action="store_true")
    d = sub.add_parser("decode")
    d.add_argument("--setting", choices=list(SETTINGS), required=True)
    d.add_argument("--unit", required=True)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    return {"gate": cmd_gate, "gate-released": cmd_gate_released, "sort-test": cmd_sort_test, "generate": cmd_generate,
            "decode": cmd_decode, "selftest": cmd_selftest, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
