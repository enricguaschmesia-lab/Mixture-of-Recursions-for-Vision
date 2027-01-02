#!/usr/bin/env python
"""The gate of the expert-choice arms on the task mixture (conf/pretrain_vision/eo_mor_mx/x_mx, xc_mx, xr_mx and their
seed-43 files). Every check has a control that must fail it. `.venv`, CPU:

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_mor_expert.py --out <file.json>

  EC1 The layer without our keys equals upstream's file (blob 48ca3050), bit for bit: loss, auxiliary loss, z-loss, logits
      and every gradient, at fp32 and under a bf16 autocast         | with share_attention it does not
  EC2 Shared attention: every weight of the block is one tensor in the three passes, and the model has as many parameters
      as the token-choice arm, routers aside                        | without the key it has more
  EC3 Looking ahead: new tokens at the end of a row change the logits of earlier positions under the top-k and not under a
      fixed cut. And the cut's pass equals the gathered pass when both take the same tokens
                                                                    | the top-k itself; another selection
  EC4 Padding is never selected by pass 2 or 3, and its content changes no real position's logits; the auxiliary loss is the
      mean over real positions by hand                              | the same without mask_padding
  EC5 One update through MoRTrainer: the gradient equals sum_m grad(CE_m + 0.016 S_m) / M by hand, for the three arms
                                                                    | S_m left out; a forward given num_items_in_batch raises
  EC6 The counts written for update 2 equal a recount from checkpoint-1 with the selection read by hooks and the keys
      derived here; the passes' totals are the capacities'          | the same with the streams shuffled
  EC7 The mixture and the trainer accept the six configs, which differ from a_mx only in their documented keys; and the course
      arm is as upstream built it, larger than x_mx by its separate attention weights
                                                                    | each of a list of other settings is refused
  EC9 xr_mx takes its tokens at random and gates them by its router: x_mx's model forced to the same tokens gives the same
      logits, and the tokens change with the seed                   | x_mx's own ranking gives other logits
  EC8 pretrain.py, 2 updates on the CPU of x_mx, xc_mx and xr_mx (smoke micro-batches, small width, fp32), a save, and a third update
      resumed from it that equals an uninterrupted run's            | preflight refuses the save under another arm
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import eo.scripts.verify_mor_mx as V                                                                        # noqa: E402

UPSTREAM_BLOB = "48ca30502336020a52a4bfb60828ae609ee111c6"
ARMS = {a: f"eo_mor_mx/{a}" for a in ("x_mx", "x_mx_s43", "xc_mx", "xc_mx_s43", "xr_mx", "xr_mx_s43")}
TINY = {"hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8}
#: the smoke runs keep the code path and shrink the width, to fit 8 GB (the full size runs 20 updates on the card before any run)
SMALL = V.RUN_SMOKE + ["precision=fp32"] + [f"++model_config.{k}={v}" for k, v in TINY.items()]
record, _CACHE = V.record, {}


def compose(arm, overrides=()):
    return V._compose(ARMS.get(arm, arm), overrides)


def build(cfg, tiny=True, seed=0, layer_class=None, edit=None, noise=0.02):
    """The arm's model as pretrain.py builds it, fp32 weights on the CPU, tiny by default."""
    from omegaconf import OmegaConf, open_dict
    import model.mor_model.expert_choice_router as R
    from model.sharing_strategy import SHARING_STRATEGY
    from model.util import load_model_from_config
    from util.config import preprocess_config
    cfg = copy.deepcopy(cfg)
    OmegaConf.set_struct(cfg, False)
    with open_dict(cfg):
        cfg.wandb, cfg.precision = False, "fp32"
        if tiny:
            for k, v in TINY.items():
                cfg.model_config[k] = v
        if edit:
            edit(cfg)
    cfg = preprocess_config(cfg)
    torch.manual_seed(seed)
    m = load_model_from_config(cfg)
    m, _ = SHARING_STRATEGY[cfg.model](cfg, m)
    live = R.MoRLlamaDecoderLayer
    try:
        if layer_class is not None:
            R.MoRLlamaDecoderLayer = layer_class
        (m.transform_layer_to_mor_expert if cfg.mor.type == "expert" else m.transform_layer_to_mor_token)(cfg)
    finally:
        R.MoRLlamaDecoderLayer = live
    if noise:
        g = torch.Generator().manual_seed(seed + 1)
        for q in m.parameters():
            q.data.add_(noise * torch.randn(q.shape, generator=g))
    return m.float(), cfg


def layers(m):
    out = [x for x in m.modules() if getattr(x, "mor_type", None) == "expert"]
    assert len(out) == 3, len(out)
    return out


def batch(stream, n=0, rows=None):
    ds = V._mixture(ARMS["x_mx"], V.SMOKE)
    b = ds[V._indices(ds, stream)[n]]
    return {k: v[:rows] for k, v in b.items()} if rows else b


def padded():
    """A micro-batch whose rows have padding, from the BEN stream."""
    for n in range(3):
        b = batch("ben1", n)
        if bool((b["attention_mask"] == 0).any()):
            return b
    raise RuntimeError("no padded micro-batch among three")


def fwd(m, b, **kw):
    return m(**{k: v for k, v in b.items() if k != "modality_ids"}, **kw)


def selections(m):
    """Hooks that keep each pass's selected positions as a (bs, seq_len) bool mask."""
    got = []

    def hook(mod, args, out):
        bs, n = args[0].shape[:2]
        s = out.selected_tokens
        got.append(s.squeeze(-1).clone() if s.dtype == torch.bool
                   else torch.zeros(bs, n, dtype=torch.bool).scatter_(1, s.squeeze(-1), True))
    return got, [x.register_forward_hook(hook) for x in layers(m)]


def run(m, b, **kw):
    got, hs = selections(m)
    with torch.no_grad():
        out = fwd(m, b, **kw)
    for h in hs:
        h.remove()
    return out, got


# ---------------------------------------------------------------------------------------------------------------- EC1
def ec1():
    src = subprocess.check_output(["git", "cat-file", "blob", UPSTREAM_BLOB], cwd=str(REPO), text=True)
    if src == (REPO / "model/mor_model/expert_choice_router.py").read_text():
        raise RuntimeError("the reference equals this tree's file")
    p = V.TMP / "upstream_expert_choice_router.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location("upstream_expert_choice_router", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def upstream(cfg):
        for k in ("share_attention", "mask_padding", "rank"):
            cfg.mor.expert.pop(k)
        cfg.mor.z_loss = True
        cfg.training.loss_per_microbatch = False

    def shared(cfg):
        upstream(cfg)
        cfg.mor.expert.share_attention = True
    b = padded()
    n = (b["labels"][:, 1:] != -100).sum()

    def numbers(cls, edit, dtype):
        m, _ = build(compose("xc_mx"), layer_class=cls, edit=edit)
        m.train()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == "bf16"):
            o = fwd(m, b, num_items_in_batch=n)
        (o.loss + o.sampling_loss + 0.001 * o.router_z_loss).backward()
        return [o.loss, o.sampling_loss, o.router_z_loss, o.logits] + [q.grad for q in m.parameters()]
    same, diff = [], []
    for d in ("fp32", "bf16"):
        ref = numbers(mod.MoRLlamaDecoderLayer, upstream, d)
        new, ctl = numbers(None, upstream, d), numbers(None, shared, d)
        eq = lambda x, y: len(x) == len(y) and all((i is None) == (j is None) and (i is None or torch.equal(i, j)) for i, j in zip(x, y))  # noqa: E731
        same.append(eq(ref, new))
        diff.append(not eq(ref, ctl))
    record("EC1 without our keys the layer is upstream's, bit for bit", all(same), f"fp32, bf16: {same}; {len(ref)} tensors each")
    record("EC1 control: with shared attention it is not", all(diff), f"fp32, bf16 differ: {diff}")


# ---------------------------------------------------------------------------------------------------------------- EC2
def ec2():
    def count(m):
        return (sum(p.numel() for p in m.parameters()), sum(p.numel() for n, p in m.named_parameters() if "mor_router" in n))
    x, _ = build(compose("x_mx"), tiny=False, noise=0)
    a, _ = build(V._compose("a_mx"), tiny=False, noise=0)
    c, _ = build(compose("x_mx"), tiny=False, noise=0, edit=lambda cfg: cfg.mor.expert.pop("share_attention"))
    L = layers(x)
    one = all(p is q and p is r for p, q, r in zip(L[0].block.parameters(), L[1].block.parameters(), L[2].block.parameters()))
    (nx, rx), (na, ra), (nc, rc) = count(x), count(a), count(c)
    record("EC2 the passes share every weight, and the model is the token arm's size less the routers", one and nx - rx == na - ra,
           f"one tensor per weight: {one}; x_mx {nx:,} ({rx:,} router), a_mx {na:,} ({ra:,} router)")
    record("EC2 control: without share_attention the model is larger", nc - rc > na - ra, f"{nc - rc:,} against {na - ra:,}")


# ---------------------------------------------------------------------------------------------------------------- EC3
def _cuts(m, b):
    """Fixed cuts that take about the trained share of b at every pass."""
    for x in layers(m):
        x.eo_keep_scores = True
    run(m, b)
    cuts = [float("-inf")]
    for x in layers(m)[1:]:
        s = x.eo_scores[~torch.isnan(x.eo_scores) & torch.isfinite(x.eo_scores)]
        k = {0: 2 / 3, 1: 1 / 2}[len(cuts) - 1]
        cuts.append(float(torch.quantile(s, 1 - k)))
    for x in layers(m):
        x.eo_keep_scores = False
    return cuts


def ec3():
    m, _ = build(compose("x_mx"))
    m.eval()
    b = batch("single", rows=2)
    n = b["input_ids"].shape[1]
    at = n - n // 4
    b2 = {k: v.clone() for k, v in b.items()}
    b2["input_ids"][:, at:] = b["input_ids"][:, at:].flip(1)
    cuts = _cuts(m, b)
    (o, s), (o2, s2) = run(m, b), run(m, b2)
    top = float((o.logits[:, :at] - o2.logits[:, :at]).abs().max())
    for x, c in zip(layers(m), cuts):
        x.eo_cut = c
    (f, sf), (f2, sf2) = run(m, b), run(m, b2)
    cut = float((f.logits[:, :at] - f2.logits[:, :at]).abs().max())
    shares = [round(float(x.float().mean()), 3) for x in sf]
    record("EC3 under a fixed cut later tokens change nothing earlier", cut < 1e-4 and all(torch.equal(x[:, :at], y[:, :at]) for x, y in zip(sf, sf2))
           and 0.5 < shares[1] < 0.8 and 0.2 < shares[2] < 0.5, f"largest change {cut:.1e}; selected shares {shares}")
    record("EC3 control: under the top-k they do", top > 1e-2 and not torch.equal(s[1][:, :at], s2[1][:, :at]), f"largest change {top:.3f}")
    for x, sel in zip(layers(m), s):
        x.eo_cut, x.eo_force = None, sel
    g, sg = run(m, b)
    d = float((g.logits - o.logits).abs().max())
    for x, sel in zip(layers(m), s2):
        x.eo_force = sel
    h, _ = run(m, b)
    dc = float((h.logits - o.logits).abs().max())
    record("EC3 the masked pass equals the gathered pass on the same tokens", d < 1e-4 and all(torch.equal(x, y) for x, y in zip(s, sg)),
           f"largest logit difference {d:.1e}")
    record("EC3 control: another selection gives other logits", dc > 1e-2, f"{dc:.3f}")


# ---------------------------------------------------------------------------------------------------------------- EC4
def ec4():
    b = padded()
    pad = b["attention_mask"] == 0
    b2 = {k: v.clone() for k, v in b.items()}
    b2["input_ids"][pad] = 17
    out = {}
    for name, edit in (("masked", None), ("unmasked", lambda c: c.mor.expert.update({"mask_padding": False}))):
        m, _ = build(compose("x_mx"), edit=edit)
        m.eval()
        # raise padding's scores: the routers of passes 2 and 3 look along the PAD embedding's direction
        with torch.no_grad():
            got, hs = [], [x.mor_router.register_forward_hook(lambda _m, i, _o: got.append(i[0].detach())) for x in layers(m)]
            fwd(m, b)
            for h in hs:
                h.remove()
            d = got[0][pad].mean(0) - got[0][~pad].mean(0)
            for x in layers(m):
                x.mor_router.router.weight.copy_(d[None] / d.norm())
        (o, s), (o2, _) = run(m, b), run(m, b2)
        m.train()
        raws = []
        hs = [x.mor_router.register_forward_hook(lambda _m, _i, r: raws.append(r.detach().squeeze(-1))) for x in layers(m)]
        got, hs2 = selections(m)
        sl = fwd(m, b).sampling_loss
        for h in hs + hs2:
            h.remove()
        alive, want = torch.ones_like(pad), 0.0
        for r, sel in zip(raws, got):
            full = torch.zeros(pad.shape)
            full[alive] = r.reshape(-1)
            use = alive & ~pad
            want += float(F.binary_cross_entropy_with_logits(full[use], sel[use].float()))
            alive = sel
        out[name] = (int((s[1] & pad).sum() + (s[2] & pad).sum()), float((o.logits - o2.logits)[~pad].abs().max()),
                     abs(float(sl) - want))
    n, d, e = out["masked"]
    record("EC4 padding is never selected after pass 1, its content changes no real position, the auxiliary loss is over real positions",
           n == 0 and d < 1e-4 and e < 1e-5, f"{int(pad.sum())} padded positions: {n} selected, largest change {d:.1e}, loss off by {e:.1e}")
    n, d, e = out["unmasked"]
    record("EC4 control: without mask_padding all three fail", n > 0 and d > 1e-3 and e > 1e-5, f"{n} selected, change {d:.3f}, loss off by {e:.1e}")


# ---------------------------------------------------------------------------------------------------------------- EC5
def ec5():
    from omegaconf import OmegaConf
    from transformers import TrainerCallback, TrainingArguments
    from eo.data import thread1_mix as TM
    from util.trainer_pt import MoRTrainer
    mbs = [batch("single"), batch("ben1"), batch("cloudsen12"), batch("kurosiwo")]
    for arm in ("x_mx", "xr_mx", "xc_mx"):
        base, pcfg = build(compose(arm))
        OmegaConf.set_struct(pcfg, False)
        grads = {}
        for name, c in (("hand", 0.016), ("without", 0.0)):
            m = copy.deepcopy(base)
            m.train()
            torch.manual_seed(5)
            for mb in mbs:
                o = fwd(m, mb)
                ((o.loss + c * o.sampling_loss) / len(mbs)).backward()
            grads[name] = {n: q.grad.clone() for n, q in m.named_parameters() if q.grad is not None}
        m = copy.deepcopy(base)
        got = {}

        class Update(torch.utils.data.Dataset):
            orders_itself = True
            collate_fn = staticmethod(TM.unwrap_microbatch)

            def __len__(self):
                return len(mbs)

            def __getitem__(self, i):
                return {k: v.clone() for k, v in mbs[i].items()}

        class Grab(TrainerCallback):
            def on_step_begin(self, *a, **k):
                torch.manual_seed(5)

            def on_pre_optimizer_step(self, args, state, control, **kw):
                got.update({n: q.grad.detach().clone() for n, q in m.named_parameters() if q.grad is not None})
        import tempfile
        with tempfile.TemporaryDirectory(dir=str(V.TMP)) as td:
            args = TrainingArguments(output_dir=td, per_device_train_batch_size=1, gradient_accumulation_steps=len(mbs), max_steps=1,
                                     learning_rate=0.0, max_grad_norm=0.0, use_cpu=True, report_to=[], save_strategy="no", logging_steps=1,
                                     dataloader_num_workers=0, remove_unused_columns=False, seed=42, disable_tqdm=True, log_level="error")
            tr = MoRTrainer(model=m, args=args, train_dataset=Update(), data_collator=Update.collate_fn, cfg=pcfg, callbacks=[Grab()])
            tr.train()
        r, rc = V._rel(got, grads["hand"]), V._rel(got, grads["without"])
        log = [x for x in tr.state.log_history if "loss" in x][0]
        if arm == "x_mx":
            record("EC5 x_mx: the trainer's gradient is the hand sum's", r < 1e-6, f"relative difference {r:.1e}; logged {log['loss']}, "
                   f"sampling loss {log.get('sampling_loss')}")
            record("EC5 control: without the auxiliary loss it is not", rc > 1e-4, f"{rc:.1e}")
            raised = V._raises(lambda: fwd(m, mbs[0], num_items_in_batch=torch.tensor(5)))
            record("EC5 control: num_items_in_batch raises", raised, str(raised))
        else:
            record(f"EC5 {arm}: the trainer's gradient is the hand sum's", r < 1e-6, f"relative difference {r:.1e}; logged {log['loss']}")


# ---------------------------------------------------------------------------------------------------------------- EC9
def ec9():
    (r, _), (x, _) = build(compose("xr_mx")), build(compose("x_mx"))
    r.eval(), x.eval()
    same = all(torch.equal(p, q) for p, q in zip(r.parameters(), x.parameters()))
    b = batch("single", rows=2)
    torch.manual_seed(1)
    o, s = run(r, b)
    torch.manual_seed(2)
    _, s2 = run(r, b)
    own, so = run(x, b)
    for m, sel in zip(layers(x), s):
        m.eo_force = sel
    f, _ = run(x, b)
    d, dc = float((f.logits - o.logits).abs().max()), float((own.logits - o.logits).abs().max())
    n = b["input_ids"].shape[1]
    record("EC9 random selection, the router's gate", same and d < 1e-4 and not torch.equal(s[1], s2[1]) and [int(x.sum(1)[0]) for x in s] == [n, int(n * 2 / 3), int(n / 3)],
           f"same weights {same}; logits off by {d:.1e}; {float((s[1] & s2[1]).float().sum() / s[1].sum()):.3f} of pass 2's tokens in common between two draws (chance 0.667)")
    record("EC9 control: the arm that ranks by score gives other logits", dc > 1e-2 and not torch.equal(s[1], so[1]), f"{dc:.3f}")


# ---------------------------------------------------------------------------------------------------------- EC6 and EC8
def _smoke(arm, tag, extra=()):
    rel = f"mor_mx/expert_gate/{tag}_{arm}"
    d = V._save_dir() / "pretrain" / rel
    if d.exists():
        shutil.rmtree(d)
    return V._pretrain(rel, ARMS[arm], SMALL + list(extra))


def _runs():
    if "runs" not in _CACHE:
        _CACHE["runs"] = {a: _smoke(a, "two") for a in ("x_mx", "xc_mx", "xr_mx")}
        for a, (r, d) in _CACHE["runs"].items():
            print(f"  {a}: exit {r.returncode}", "" if r.returncode == 0 else (r.stdout + r.stderr)[-1500:], flush=True)
    return _CACHE["runs"]


def _lines(d):
    rows = [json.loads(x) for x in (d / "expert_shares.jsonl").read_text().splitlines()]
    return rows[0].get("header"), {x["step"]: x for x in rows if "step" in x}


def ec6():
    from eo.data import thread1_mix as TM
    from eo.routing import mx_classes as MX
    from eo.train.expert_choice import BANDS
    r, d = _runs()["x_mx"]
    hdr, rows = _lines(d)
    m, _ = build(compose("x_mx"), noise=0)
    sd = torch.load(d / "checkpoint-1" / "pytorch_model.bin", map_location="cpu", weights_only=True)
    miss = m.load_state_dict(sd, strict=False)
    if miss.missing_keys or miss.unexpected_keys:
        raise RuntimeError(f"partial load {miss}")
    m.eval()
    ds, key = V._mixture(ARMS["x_mx"], V.SMOKE), MX.MixKey(85680)
    cls, band = torch.zeros(len(MX.STREAMS) * len(MX.CLASSES), 3).long(), torch.zeros(len(MX.STREAMS) * BANDS, 3).long()
    shuf, want, ends = torch.zeros_like(cls), [0, 0, 0], 0
    M = ds.microbatches_per_update
    for j, i in enumerate(range(M, 2 * M)):
        b = ds[i]
        s = MX.STREAM_INDEX[ds.stream_at(i)[0]]
        _, sel = run(m, b)
        c = V._expected_classes(key, b["input_ids"], b["attention_mask"], ds.stream_at(i)[0])
        ln = b["attention_mask"].sum(1)
        L = b["input_ids"].shape[1]
        ends += int((ln < L).sum())              # a padded row's last position predicts nothing and has no class
        for p, x in enumerate(sel):
            want[p] += x.shape[0] * [L, int(L * 2 / 3), int(L * 1 / 3)][p]
            for row in range(x.shape[0]):
                every = x[row].nonzero().squeeze(-1)      # the class table keeps padding as its own class, the bands leave it out
                t = every[every < ln[row]]
                band[:, p] += torch.bincount(s * BANDS + (t * BANDS) // ln[row], minlength=band.shape[0])
                k = c[row][every]
                k = k[k >= 0]
                cls[:, p] += torch.bincount(s * len(MX.CLASSES) + k, minlength=cls.shape[0])
                shuf[:, p] += torch.bincount(((s + 1) % len(MX.STREAMS)) * len(MX.CLASSES) + k, minlength=cls.shape[0])
    got_c, got_b = torch.tensor(rows[2]["class"]), torch.tensor(rows[2]["band"])
    tot = got_b.sum(0).tolist()
    pads = got_c.view(len(MX.STREAMS), len(MX.CLASSES), 3)[:, MX.CLASS_INDEX["pad"]].sum(0).tolist()
    ok = torch.equal(got_c, cls) and torch.equal(got_b, band) and pads[0] + ends == want[0] - tot[0] and pads[1:] == [0, 0]
    record("EC6 the written counts equal a recount from the save", ok and tot[1:] == want[1:],
           f"classes off {int((got_c != cls).sum())}, bands off {int((got_b != band).sum())}; selected per pass {tot}, by capacity {want}, padding {pads} and {ends} row ends; "
           f"ties {rows[2]['ties']}")
    record("EC6 control: with the streams shuffled they do not", not torch.equal(got_c, shuf), f"{int((got_c != shuf).sum())} cells off")


def ec8():
    import math
    runs, bad, info = _runs(), [], []
    for a, (r, d) in runs.items():
        if r.returncode:
            bad.append(f"{a}: exit {r.returncode}")
            continue
        log = V._log_lines(d)
        vals = [(float(x["loss"]), float(x["grad_norm"])) for x in log]
        if len(log) != 2 or not all(math.isfinite(v) for t in vals for v in t) or abs(vals[0][0] - math.log(85680)) > 1:
            bad.append(f"{a}: {vals}")
        if sorted(_lines(d)[1]) != [1, 2]:
            bad.append(f"{a}: count lines {sorted(_lines(d)[1])}")
        info.append(f"{a} {[tuple(round(v, 3) for v in t) for t in vals]}")
    record("EC8 two updates through pretrain.py", not bad, "; ".join(bad or info))
    # a third update, resumed from checkpoint-2 and uninterrupted
    for a in ("x_mx", "xr_mx"):
        r3, d3 = _smoke(a, "three", ["stop_steps=3"])
        src = runs[a][1]
        r, _ = V._pretrain(str(src.relative_to(V._save_dir() / "pretrain")), ARMS[a],
                           SMALL + ["stop_steps=3", "resume_from_checkpoint=true"])
        if r.returncode or r3.returncode:
            record(f"EC8 {a}: resume", False, (r.stdout + r.stderr)[-800:] if r.returncode else (r3.stdout + r3.stderr)[-800:])
            continue
        f = lambda d, k: torch.load(d / f"checkpoint-{k}" / "pytorch_model.bin", map_location="cpu", weights_only=True)  # noqa: E731
        w, v, v2 = f(src, 3), f(d3, 3), f(d3, 2)
        off, step = max(float((w[k] - v[k]).abs().max()) for k in w), max(float((v[k] - v2[k]).abs().max()) for k in v)
        same = _lines(src)[1][3]["band"] == _lines(d3)[1][3]["band"]
        record(f"EC8 {a}: the resumed third update is the uninterrupted run's", off < 1e-3 * step and same,
               f"largest weight difference {off:.1e} against {step:.1e} for one update; counts equal: {same}")
    from eo.train import preflight as PF
    import os

    def check(arm, d):
        return PF.check_resume_checkpoint(PF.PreflightContext(
            gpu_alias="titanx", run_dir=d, config_path=REPO / "conf/pretrain_vision" / f"{V.ARMS.get(arm) or ARMS[arm]}.yaml", overrides={},
            env=dict(os.environ), check_torch=False, allow_existing=True, resuming=True, n_gpus=1))
    good = {a: check(a, runs[a][1]).ok for a in ("x_mx", "xc_mx", "xr_mx")}
    wrong = {f"{s} as {t}": check(t, runs[s][1]) for s, t in (("x_mx", "a_mx"), ("x_mx", "r_mx"), ("xc_mx", "a_mx"), ("xr_mx", "v5_mx"))}
    rand = PF._checkpoint_arm(Path("."), ["model.layers.1.block.0.mlp.up_proj.weight"], {})
    record("EC8 preflight accepts each save under its own arm", all(good.values()) and rand == (True, True, True), f"{good}; a save without a router reads as the random-router kind: {rand}")
    record("EC8 control: and refuses it under another", not any(v.ok for v in wrong.values()), "; ".join(f"{k}: {'ACCEPTED' if v.ok else 'refused'}" for k, v in wrong.items()))


# ---------------------------------------------------------------------------------------------------------------- EC7
def ec7():
    from eo.train.expert_choice import config_problems
    from eo.data import thread1_mix as TM
    probs = {a: config_problems(compose(a)) for a in ARMS}
    a = V._loaded("eo_mor_mx/a_mx")
    E = ("mor.type", "mor.router_type", "mor.z_loss", "mor.expert.alpha", "mor.expert.coeff", "mor.expert.share_attention",
         "mor.expert.mask_padding", "mor.expert.rank")
    S = ("seed", "thread1.replay.record")
    allowed = {"x_mx": E, "x_mx_s43": E + S, "xc_mx": E + ("precision",), "xc_mx_s43": E + S + ("precision",),
               "xr_mx": E + ("mor.expert.select",), "xr_mx_s43": E + S + ("mor.expert.select",)}
    extra = {k: V._covered(V._diff_keys(a, V._loaded(ARMS[k])), v) for k, v in allowed.items()}
    built = {k: not V._raises(lambda k=k: TM._check_run(compose(k), TM.Thread1Config.from_cfg(compose(k)))) if hasattr(TM.Thread1Config, "from_cfg")
             else len(V._mixture(ARMS[k], V.SMOKE)) > 0 for k in ("x_mx", "xc_mx", "xr_mx")}
    seeds = {k: int(compose(k).seed) for k in ARMS}
    record("EC7 the six configs are accepted and differ from a_mx only in their documented keys",
           not any(probs.values()) and not any(extra.values()) and all(built.values()) and all(v == (43 if k.endswith("s43") else 42) for k, v in seeds.items()),
           f"problems {probs}; other keys {extra}; mixture builds {built}; seeds {seeds}")
    size = {k: sum(p.numel() for p in build(compose(k), noise=0)[0].parameters()) for k in ("x_mx", "xc_mx", "xr_mx")}
    record("EC7 x_mx and xr_mx have one size, xc_mx is larger", size["x_mx"] == size["xr_mx"] < size["xc_mx"], str(size))
    other = ["mor.expert.alpha=0.5", "mor.expert.rank=as_coded", "precision=bf16", "mor.expert.coeff=0.001", "mor.expert.coeff=0.01",
             "mor.expert.share_attention=false", "mor.expert.mask_padding=false", "mor.expert.sampling=aux_router", "mor.expert.router_func=tanh",
             "mor.expert.gating=none", "mor.expert.cap_warmup_step=100", "mor.expert.include_first=false", "mor.router_type=mlp", "mor.z_loss=true",
             "mor.rand_router=true", "+mor.expert.select=other", "mor.temp=2.0", "mor.capacity='1.0,0.5,0.25'", "recursive.num_recursion=2", "recursive.sharing=cycle", "recursive.enable=false",
             "+gradient_checkpointing=true", "mor.token.balancing=loss_free", "kv_sharing.enable=true"]
    res = {}
    for o in other:
        try:
            res[o] = bool(config_problems(compose("x_mx", [o])))
        except Exception as e:                                                                                  # noqa: BLE001
            try:
                res[o] = bool(config_problems(compose("x_mx", ["+" + o.lstrip("+")] if not o.startswith("+") else [o[1:]])))
            except Exception:                                                                                   # noqa: BLE001
                res[o] = f"not composed: {type(e).__name__}"
    record("EC7 control: every other setting is refused", all(v is True for v in res.values()), f"{sum(v is True for v in res.values())} of {len(res)}; "
           f"not: {[(k, v) for k, v in res.items() if v is not True]}")
    record("EC7 control: the mixture refuses one too", V._raises(lambda: TM.build_train(compose("x_mx", V.SMOKE + ["mor.expert.alpha=0.5"]))), "alpha 0.5")


ORDER = ("EC1", "EC2", "EC3", "EC4", "EC5", "EC9", "EC7", "EC6", "EC8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=",".join(ORDER))
    ap.add_argument("--out")
    a = ap.parse_args()
    only = a.only.split(",")
    if set(only) - set(ORDER):
        raise SystemExit(f"known checks: {ORDER}")
    V._env()
    t0 = time.time()
    for k in ORDER:
        if k in only:
            try:
                globals()[k.lower()]()
            except Exception as e:                                                                              # noqa: BLE001
                import traceback
                traceback.print_exc()
                record(f"{k} crashed", False, f"{type(e).__name__}: {str(e)[:300]}")
    n = sum(r["ok"] for r in V.RESULTS)
    print(f"\n{n} of {len(V.RESULTS)} checks pass ({time.time() - t0:.0f} s)")
    if a.out:
        Path(a.out).write_text(json.dumps({"results": V.RESULTS, "only": only, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))
    return 0 if n == len(V.RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
