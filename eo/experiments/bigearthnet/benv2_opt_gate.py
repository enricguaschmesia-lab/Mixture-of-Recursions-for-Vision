#!/usr/bin/env python
"""BEN v2 optimisation: the gate before any GPU job (docs/plans/a4_ben_v2_optimize.md, "Gates"). `.venv`, CPU.

    python eo/experiments/bigearthnet/benv2_opt_gate.py [--only overlays,...] [--out JSON]

Each check has a deliberately broken control that must fail it. Groups:
  overlays   each optimisation overlay differs from benv2_t6_t3 in exactly its keys; O2's schedule arithmetic and HF's own
             warmup-stable-decay scheduler built from it; controls: a mismatched pair, a wrong schedule.
More groups are added with the code they check (defaults, rfs, order, dihedral, crossfit).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

RESULTS = []
T6 = "eo_ben/benv2_t6_t3"
E = 313
#: overlay -> the flat keys in which it must differ from T6's (and nothing else)
OVERLAYS = {
    "eo_ben/benv2_opt_e24": {"num_train_steps", "stop_steps", "num_warmup_steps", "lr_scheduler_kwargs.num_decay_steps"},
    "eo_ben/benv2_opt_rfs": {"ben.oversample.method", "ben.oversample.tau"},
    "eo_ben/benv2_opt_rand": {"ben.order"},
}


def record(name, ok, detail):
    RESULTS.append((name, "PASS" if ok else "FAIL", detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def _compose(name, overrides=()):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(REPO / "conf/pretrain_vision"), version_base=None):
        return compose(config_name=name, overrides=list(overrides))


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def flat_cfg(name, overrides=()):
    from omegaconf import OmegaConf
    return _flat(OmegaConf.to_container(_compose(name, overrides), resolve=False))


def diff(x, y):
    return {k for k in set(x) | set(y) if x.get(k, "<absent>") != y.get(k, "<absent>")}


def wsd_lrs(flat, steps):
    """HF's own warmup-stable-decay scheduler, built from a composed config, read at `steps`."""
    import torch
    from transformers import get_scheduler
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=flat["learning_rate"])
    sch = get_scheduler(flat["lr_scheduler_type"], opt, num_warmup_steps=flat["num_warmup_steps"],
                        num_training_steps=flat["num_train_steps"],
                        scheduler_specific_kwargs={"num_decay_steps": flat["lr_scheduler_kwargs.num_decay_steps"],
                                                   "decay_type": flat.get("lr_scheduler_kwargs.decay_type", "linear")})
    out, s = {}, 0
    for t in range(max(steps) + 1):
        if t in steps:
            out[t] = sch.get_last_lr()[0]
        opt.step()
        sch.step()
    return out


def g_overlays():
    t6 = flat_cfg(T6)
    for name, keys in OVERLAYS.items():
        f = flat_cfg(name)
        d = diff(t6, f)
        record(f"overlay {name}: differs from {T6} in exactly its keys", d == keys, f"diff {sorted(d)}")
    # control: a mismatched pair (T3 without the date) differs in other keys than O2's
    t3 = flat_cfg("eo_ben/benv2_lora_e12")
    d = diff(t6, t3)
    record("overlay control: benv2_lora_e12 against T6 is flagged", d != OVERLAYS["eo_ben/benv2_opt_e24"],
           f"diff {sorted(d)}")
    # O2's arithmetic and HF's scheduler
    f = flat_cfg("eo_ben/benv2_opt_e24")
    n = 24 * E
    arith = (f["num_train_steps"] == f["stop_steps"] == n and f["num_warmup_steps"] == int(0.05 * n)
             and f["lr_scheduler_kwargs.num_decay_steps"] == int(0.2 * n) and f["save_steps"] == E
             and f["learning_rate"] == 1e-3 and f["ben.date"] == "first" and n % f["save_steps"] == 0)
    record("O2 schedule: 24 x 313 steps, warmup int(5%), decay int(20%), a save every epoch", arith,
           f"steps {f['num_train_steps']} warmup {f['num_warmup_steps']} decay "
           f"{f['lr_scheduler_kwargs.num_decay_steps']} save {f['save_steps']}")
    w, dstart = f["num_warmup_steps"], n - f["lr_scheduler_kwargs.num_decay_steps"]
    lr = wsd_lrs(f, {0, w, dstart, (dstart + n) // 2, n - 1})
    ok = (lr[0] == 0.0 and abs(lr[w] - 1e-3) < 1e-12 and abs(lr[dstart] - 1e-3) < 1e-12
          and abs(lr[(dstart + n) // 2] - 5e-4) < 2e-6 and lr[n - 1] < 1e-5)
    record("O2 scheduler (HF's WSD from the composed config): 0 at 0, peak from warmup to the decay, linear to ~0", ok,
           {k: f"{v:.3g}" for k, v in sorted(lr.items())})
    # control: T6's own schedule read at O2's points is not O2's (its decay starts at 3005)
    lr6 = wsd_lrs(flat_cfg(T6), {dstart - 1})
    record("O2 scheduler control: T6's scheduler at step 6009 is not at the peak", lr6[dstart - 1] < 1e-4,
           f"T6 lr at {dstart - 1}: {lr6[dstart - 1]:.3g}")


def g_crossfit():
    """The cross-fitting machinery of benv2_opt_infer.py, on T6's final S2 read (no O3 number is computed here)."""
    import numpy as np
    from eo.experiments.bigearthnet import benv2_opt_infer as I
    y, s, rows = I.final_reads()["S2"]
    h = I.halves(rows)
    pid = I.patch_ids()[rows]
    ok = (len(h) == 4000 and set(np.unique(h)) == {0, 1} and (h == 0).sum() == (h == 1).sum() == 2000
          and len(set(pid[h == 0]) & set(pid[h == 1])) == 0)
    o = np.argsort(pid, kind="mergesort")
    alt = (h[o] == np.arange(len(o)) % 2).all()
    record("crossfit halves: disjoint, cover val, 2,000 each, alternating in sorted patch id", ok and alt,
           f"sizes {(h == 0).sum()}/{(h == 1).sum()}")
    hb = h.copy(); hb[:10] = 0
    okc = not ((hb == 0).sum() == (hb == 1).sum())
    record("crossfit halves control: a split with 10 rows moved is unbalanced", okc, f"sizes {(hb == 0).sum()}/{(hb == 1).sum()}")
    plain = I.macro(y, s > 0.5)
    f = I.prior_f()
    a = I.macro(y, I.prior_apply(f)(s, (0.5, 0.0)))
    b = I.macro(y, I.perclass_apply(s, np.full(19, 0.5)))
    pred, _ = I.crossfit(y, s, h, lambda yy, ss: (0.5, 0.0), I.prior_apply(f))
    c = I.macro(y, pred)
    record("crossfit identity: (t, alpha) = (0.5, 0), thresholds all 0.5, and a fixed (0.5, 0) cross-fit reproduce the "
           "plain macro F1 exactly", a == b == c == plain, f"{plain:.4f} / {a:.4f} / {b:.4f} / {c:.4f}")
    d = I.macro(y, I.prior_apply(f)(s, (0.45, 0.0)))
    record("crossfit identity control: t = 0.45 does not reproduce it", d != plain, f"{d:.4f} vs {plain:.4f}")
    # the class prior file is the one fixed at 14:23
    import hashlib
    hp = hashlib.sha256(I.PRIOR.read_bytes()).hexdigest()
    record("class prior: the file fixed before any O3 number (SHA-256 d2da89fa...)", hp.startswith("d2da89fa"), hp[:16])
    # the bootstrap: a prediction against itself has a zero interval; against a different one, not
    ci, dd = I.boot_delta(y, s > 0.5, s > 0.5, n=50)
    ci2, dd2 = I.boot_delta(y, s > 0.3, s > 0.5, n=50)
    record("crossfit bootstrap: identical predictions give exactly 0; a different threshold does not",
           ci == [0.0, 0.0] and dd == 0.0 and dd2 != 0.0 and ci2[0] != ci2[1], f"{ci} {dd}; {ci2} {dd2:.3f}")


# ------------------------------------------------------------------ helpers for the code groups
#: The code before the optimisation's changes (the fork's 1ab26da): "defaults unchanged" compares against it, so the check
#: keeps its meaning after the optimisation's own commit. BENV2_OPT_BASE_REF overrides it; GIT_DIR lets an archive's tree
#: read it through the repository's git directory (as verify_benv2_ft's ZB9 does).
BASE_REF = __import__("os").environ.get("BENV2_OPT_BASE_REF", "1ab26da")


def _head_module(rel, name):
    """The module at `rel` as the base ref has it (git show), imported under its own name (verify_benv2_ft's _head_module)."""
    import importlib.util
    import os
    import subprocess
    import tempfile
    git = ["git", "--git-dir", os.environ["GIT_DIR"]] if os.environ.get("GIT_DIR") else ["git", "-C", str(REPO)]
    src = subprocess.run(git + ["show", f"{BASE_REF}:{rel}"], capture_output=True, text=True, check=True).stdout
    tmp = Path(tempfile.mkdtemp(prefix="optgate_")) / f"{name}.py"
    tmp.write_text(src)
    spec = importlib.util.spec_from_file_location(name, tmp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _same(a, b):
    import torch
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _t6_ds(role="train", condition="random", **kw):
    from eo.data import ben_dataset as D
    cfg = _compose(T6, ["finetune.init_from=/x"])
    return D.from_config(cfg, role, condition=condition, **kw), cfg


def _toy_model(seed=0):
    """A tiny Llama on the nc temporal table (81,296 ids), CPU, fp32: enough for decode_labels' plumbing."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=81296, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=4, max_position_embeddings=512, tie_word_embeddings=False)
    m = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():                    # make BEN's 21 rows of the head matter: scale them so the toy is not uniform
        m.lm_head.weight[81188:81209] *= 40.0
    return m


def g_defaults():
    """Without any new key, BEN v2's examples, prompts and decodes equal HEAD's code's."""
    import numpy as np
    import torch
    from eo.data import ben_dataset as D
    from eo.data import ben_vocab_nc as VNC
    from eo.eval import ben as E
    H = _head_module("eo/data/ben_dataset.py", "ben_dataset_head_opt")
    HE = _head_module("eo/eval/ben.py", "eval_ben_head_opt")
    n = n_ok = 0
    for role, cond in (("train", "random"), ("val", "random"), ("val", "S1S2")):
        a = H.BenTokenDataset(root=D.BENV2_ROOT, role=role, condition=cond, source="benv2", vocab=VNC, date="first",
                              max_length=421)
        b = D.BenTokenDataset(root=D.BENV2_ROOT, role=role, condition=cond, source="benv2", vocab=VNC, date="first",
                              max_length=421)
        pos = np.random.default_rng(2).choice(len(a), 25, replace=False)
        for ep in (0, 5):
            a.set_epoch(ep)
            b.set_epoch(ep)
            for p_ in pos:
                n += 1
                n_ok += int(_same(a[int(p_)], b[int(p_)]))
    pr = all(torch.equal(a.prompt(int(p_), c), b.prompt(int(p_), c)) for p_ in pos[:5] for c in D.CONDITIONS)
    ds, cfg = _t6_ds("train")
    old = H.BenTokenDataset(root=D.BENV2_ROOT, role="train", condition="random", source="benv2", vocab=VNC, date="first",
                            max_length=cfg.max_length, seed=cfg.seed)
    fc = all(_same(ds[i], old[i]) for i in range(0, len(ds), 1000)) and ds.order == "canonical" \
        and ds.oversample is None and ds.dihedral is None
    record(f"defaults: BEN v2 examples (train/val, epochs 0 and 5), prompts and T6's from_config equal {BASE_REF}'s code's",
           n_ok == n and pr and fc, f"{n_ok}/{n} examples, prompts {pr}, from_config(T6) {fc}")
    # control: each option on differs
    rnd = D.BenTokenDataset(root=D.BENV2_ROOT, role="train", condition="random", source="benv2", vocab=VNC, date="first",
                            max_length=421, order="random")
    ovs = D.BenTokenDataset(root=D.BENV2_ROOT, role="train", condition="random", source="benv2", vocab=VNC, date="first",
                            max_length=421, oversample={"method": "rfs", "tau": 0.1})
    multi = [i for i in range(len(old)) if len(old.classes(int(old.rows[i]))) >= 3][:30]
    d_r = sum(not _same(old[i], rnd[i]) for i in multi)
    d_o = sum(not _same(old[i], ovs[i]) for i in range(0, 2000, 40))
    record("defaults control: order=random and oversample each change examples", d_r > 0 and d_o > 0,
           f"random order changed {d_r}/{len(multi)} multi-class examples; oversampling changed {d_o}/50 positions")
    # decode_labels with order=None equals HEAD's on a toy model
    m = _toy_model()
    prompts = torch.stack([b.prompt(int(p_), "S2") for p_ in pos[:4]])
    pp = b.prompt_positions(int(pos[0]), "S2").unsqueeze(0).expand(4, -1).contiguous()
    r_new = E.decode_labels(m, prompts, k_samples=4, greedy=True, seed=3, position_ids=pp)
    r_old = HE.decode_labels(m, prompts, k_samples=4, greedy=True, seed=3, position_ids=pp)
    same = all(np.array_equal(r_new[k], r_old[k]) for k in ("greedy", "marginal", "sample_freq", "slot_mass"))
    r_any = E.decode_labels(m, prompts, k_samples=4, greedy=True, seed=3, position_ids=pp, order="any")
    diff_any = not np.array_equal(r_any["marginal"], r_old["marginal"])
    record(f"defaults decode: order=None equals {BASE_REF}'s decode_labels on a toy nc model; order='any' differs (control)",
           same and diff_any, f"equal {same}, any differs {diff_any}; greedy steps {r_new['greedy_steps']}")


def g_rfs():
    import numpy as np
    from eo.data import ben_dataset as D
    from eo.data import ben_vocab_nc as VNC
    ds, cfg = _t6_ds("train")
    ov = flat_cfg("eo_ben/benv2_opt_rfs")
    o3, _ = (lambda c: (__import__("eo.data.ben_dataset", fromlist=["x"]).from_config(c, "train"), c))(
        _compose("eo_ben/benv2_opt_rfs", ["finetune.init_from=/x"]))
    o3v = D.from_config(_compose("eo_ben/benv2_opt_rfs", ["finetune.init_from=/x"]), "val")
    wired = o3.oversample == {"method": "rfs", "tau": 0.1} and o3v.oversample is None
    record("rfs overlay: benv2_opt_rfs sets ben.oversample {rfs, 0.1} on the training role only", wired,
           f"train {o3.oversample}, val {o3v.oversample}")
    want = {16: 6.32, 14: 5.63, 12: 1.92, 11: 1.87, 1: 1.83, 15: 1.43, 3: 1.26, 7: 1.25, 2: 1.0, 9: 1.0}
    fac = all(abs(o3.rfs_class[c] - v) < 0.01 for c, v in want.items())
    lab = np.array([[c in ds.classes(int(r)) for c in range(19)] for r in ds.rows])
    sums = float(o3.rfs_patch.sum())
    shares = {}
    ok_counts = True
    for ep in (0, 1, 7):
        o3.set_epoch(ep)
        idx, cp = o3.rfs_epoch()
        e = len(o3.rows) * o3.rfs_patch / o3.rfs_patch.sum()
        cnt = np.bincount(idx, minlength=len(o3.rows))
        ok_counts &= len(idx) == 20000 and bool(((cnt == np.floor(e)) | (cnt == np.ceil(e))).all())
        ok_counts &= bool((cp == np.concatenate([np.arange(c) for c in cnt[cnt > 0]])).all())
        shares[ep] = lab[idx].mean(0)
    # The pre-registered shares are EXPECTED shares (each patch at e_i); one epoch's draws round each patch to floor or
    # ceil, which moves a common class's share by up to ~0.002 (arable land: 7,488 patches), so the realised shares are
    # bounded at 0.003 around the expectation (first gate run, 14:58: the realised epoch-0 share of arable land read
    # 0.3706 against 0.3692 expected, the code being right).
    tab = {16: 0.0139, 14: 0.0157, 12: 0.0472, 11: 0.0475, 1: 0.0494, 2: 0.3692}
    e_all = len(o3.rows) * o3.rfs_patch / o3.rfs_patch.sum()
    exp_sh = (e_all[:, None] * lab).sum(0) / len(o3.rows)
    sh_ok = all(abs(exp_sh[c] - v) < 1e-3 for c, v in tab.items())
    drift = max(float(np.abs(shares[ep] - exp_sh).max()) for ep in shares)
    record("rfs draws: 20,000 a epoch, floor/ceil of e_i, copy indices, factors and expected class shares as "
           "pre-registered; realised shares within 0.003 of them",
           fac and ok_counts and sh_ok and drift < 3e-3 and abs(sums - 22825) < 1,
           f"sum r {sums:.0f}; expected shares: " + ", ".join(f"{c}: {exp_sh[c]:.4f}" for c in tab)
           + f"; max realised drift over epochs 0, 1, 7: {drift:.4f}")
    # copy 0's condition equals T6's; copies differ; epochs differ
    o3.set_epoch(3)
    ds.set_epoch(3)
    idx, cp = o3.rfs_epoch()
    c0 = [i for i in range(20000) if cp[i] == 0][:200]
    same0 = all(o3.inputs_for(int(idx[i]), 0) == ds.inputs_for(int(idx[i])) for i in c0)
    multi = [i for i in range(20000) if cp[i] >= 1][:200]
    differ = sum(o3.inputs_for(int(idx[i]), int(cp[i])) != o3.inputs_for(int(idx[i]), 0) for i in multi)
    o3.set_epoch(4)
    idx4, _ = o3.rfs_epoch()
    record("rfs keys: copy 0 draws T6's condition; later copies draw their own; epochs resample",
           same0 and differ > 50 and not np.array_equal(idx, idx4), f"copy 0 equal {same0}; {differ}/{len(multi)} copies "
           f"differ from copy 0; epoch 3 vs 4 differ {not np.array_equal(idx, idx4)}")
    # control: a negligible tau gives no oversampling, so the class shares fail the table
    ctl = D.BenTokenDataset(root=D.BENV2_ROOT, role="train", condition="random", source="benv2", vocab=VNC, date="first",
                            max_length=421, oversample={"method": "rfs", "tau": 1e-9})
    e_c = len(ctl.rows) * ctl.rfs_patch / ctl.rfs_patch.sum()
    sh_c = (e_c[:, None] * lab).sum(0) / len(ctl.rows)
    record("rfs control: tau -> 0 fails the pre-registered class shares", not all(abs(sh_c[c] - v) < 1e-3 for c, v in tab.items()),
           f"coastal wetlands {sh_c[16]:.4f} (table 0.0139), moors {sh_c[12]:.4f} (0.0472)")


def g_order():
    import numpy as np
    import torch
    from eo.data import ben_dataset as D
    from eo.data import ben_vocab_nc as VNC
    from eo.eval import ben as E
    cfg = _compose("eo_ben/benv2_opt_rand", ["finetune.init_from=/x"])
    tr, va = D.from_config(cfg, "train"), D.from_config(cfg, "val")
    t6, _ = _t6_ds("train")
    record("order overlay: benv2_opt_rand sets ben.order random on every role", tr.order == va.order == "random",
           f"train {tr.order}, val {va.order}")
    n = ok = perm_ok = 0
    differ_ep = 0
    for i in range(0, 20000, 97):
        row = int(tr.rows[i])
        true = sorted(tr.classes(row))
        for ep in (0, 1):
            tr.set_epoch(ep)
            t6.set_epoch(ep)
            ex, e6 = tr[i], t6[i]
            ids = ex["input_ids"]
            lab = ex["labels"]
            keep = lab != -100
            blk = lab[keep].tolist()                     # c_1..c_k, EO_BEN (the targets)
            n += 1
            body, eo = blk[:-1], blk[-1]
            cls = [VNC.CLASS_IDS.index(t) for t in body]
            perm_ok += int(sorted(cls) == true and eo == VNC.EO_BEN and len(set(cls)) == len(cls))
            # everything but the label block's order equals T6's example (same condition draw)
            ok += int(torch.equal(e6["input_ids"][~keep], ids[~keep]) and torch.equal(e6["position_ids"], ex["position_ids"]))
        tr.set_epoch(0); a = tr.block_ids(true, i); tr.set_epoch(1); b = tr.block_ids(true, i)
        differ_ep += int(a != b)
    record("order blocks: a permutation of the true classes, BO_BEN first, EO_BEN last; everything else is T6's example; "
           "the permutation is redrawn each epoch", perm_ok == n and ok == n and differ_ep > 20,
           f"{perm_ok}/{n} permutations, {ok}/{n} equal outside the block, {differ_ep} blocks redrawn between epochs 0 and 1")
    # the any-order decoder: its Rao-Blackwellized marginal agrees with the sample frequency at large K
    m = _toy_model(1)
    va.set_epoch(0)
    prompts = torch.stack([va.prompt(i, "S2") for i in (0, 1)])
    pp = va.prompt_positions(0, "S2").unsqueeze(0).expand(2, -1).contiguous()
    K = 1500

    def zscore(r):
        f, mg = r["sample_freq"], r["marginal"]
        se = np.sqrt(np.clip(f * (1 - f), 1e-4, None) / K)
        return float(np.abs(mg - f).max() / se.max()), float(np.abs(mg - f).max())
    za, da = zscore(E.decode_labels(m, prompts, k_samples=K, greedy=False, seed=5, position_ids=pp, order="any"))
    zc, dc = zscore(E.decode_labels(m, prompts, k_samples=K, greedy=False, seed=5, position_ids=pp))
    record("order decoder: the any-order and the canonical Rao-Blackwellized marginals agree with their sample "
           "frequencies at K = 1500 (within 5 standard errors)", za < 5 and zc < 5,
           f"any: max |RB - freq| {da:.4f} ({za:.1f} SE); canonical {dc:.4f} ({zc:.1f} SE)")
    # control: an any-order decoder whose mask forgets the emitted classes re-emits them and overcounts
    orig = E._restricted

    def broken(logits, last, allowed=E.ALLOWED, emitted=None):
        return orig(logits, last, allowed, torch.zeros_like(emitted) if emitted is not None else None)
    E._restricted = broken
    try:
        zb, db = zscore(E.decode_labels(m, prompts, k_samples=K, greedy=False, seed=5, position_ids=pp, order="any"))
    finally:
        E._restricted = orig
    record("order decoder control: a mask that forgets emitted classes breaks the agreement", zb > 5,
           f"max |RB - freq| {db:.4f} ({zb:.1f} SE)")


def g_decode():
    """benv2_opt_decode.py: decode_steps samples exactly as decode_labels (same marginal, same sets) and records steps
    whose RB sum is the marginal; views reach the prompt (view 0 = the main root's prompt)."""
    import numpy as np
    import torch
    from eo.eval import ben as E
    from eo.experiments.bigearthnet import benv2_opt_decode as OD
    ds, _ = _t6_ds("val", condition="S2")
    m = _toy_model(2)
    prompts = torch.stack([ds.prompt(i, "S2") for i in range(6)])
    pp = ds.prompt_positions(0, "S2").unsqueeze(0).expand(6, -1).contiguous()
    a = E.decode_labels(m, prompts, k_samples=8, greedy=False, seed=11, position_ids=pp)
    b = OD.decode_steps(m, prompts, k_samples=8, seed=11, position_ids=pp)
    same = np.allclose(a["marginal"], b["marginal"], atol=1e-6) and np.array_equal(a["sample_freq"], b["sample_freq"])
    z = dict(b, truth=np.stack([np.isin(np.arange(19), ds.classes(int(ds.rows[i]))) for i in range(6)]))
    sk = OD.skips(z)
    record("decode steps: decode_steps reproduces decode_labels (seed 11, K 8) and its recorded steps sum to the marginal",
           same and sk["rb_from_steps_max_abs_err"] < 1e-3,
           f"marginals equal {same}; RB from steps max err {sk['rb_from_steps_max_abs_err']:.2e}; miss split {sk['miss_split']}")
    c = OD.decode_steps(m, prompts, k_samples=8, seed=12, position_ids=pp)
    record("decode steps control: another seed gives other sets", not np.array_equal(c["emitted"], b["emitted"]),
           "seed 12 vs 11")


def g_dihedral():
    """O4b: the dihedral root (benv2_opt_d8.py check), the overlay, and the examples and prompts built from it."""
    import json as _json
    import numpy as np
    import torch
    from eo.data import ben_dataset as D
    root = Path("/data/enric/data/geobench2_tta/benv2/tok")
    ck = _json.loads((root / "check.json").read_text()) if (root / "check.json").exists() else {}
    record("dihedral root: benv2_opt_d8.py check passes (view 0 = Step 2's tokens, 64 rows x 8 views re-encoded equal, "
           "each with a control)", bool(ck.get("all_pass")),
           {m: {k: ck.get(m, {}).get(k) for k in ("complete", "view0_equal_step2", "control_view1_equal_step2")}
            for m in ("S2L2A", "S1GRD")})
    t6 = flat_cfg(T6)
    f = flat_cfg("eo_ben/benv2_opt_d8")
    record("dihedral overlay: benv2_opt_d8 differs from T6 in exactly ben.dihedral", diff(t6, f) == {"ben.dihedral"},
           f"diff {sorted(diff(t6, f))}")
    cfg = _compose("eo_ben/benv2_opt_d8", ["finetune.init_from=/x"])
    tr, va = D.from_config(cfg, "train"), D.from_config(cfg, "val")
    t6ds, _ = _t6_ds("train")
    record("dihedral wiring: the training role reads the root, val does not", tr.dihedral == str(root) and va.dihedral is None,
           f"train {tr.dihedral}, val {va.dihedral}")
    S2 = np.load(root / "S2L2A_tok224/tokens.npy", mmap_mode="r")
    S1 = np.load(root / "S1GRD_tok224/tokens.npy", mmap_mode="r")
    from eo.data import ben_vocab_nc as VNC
    off2 = VNC.get_modality("S2L2A").codebook_offset
    off1 = VNC.get_modality("S1GRD").codebook_offset
    counts = np.zeros(8, int)
    ok_tok = ok_v0 = n_v0 = ok_cond = 0
    n = 0
    for ep in (0, 3):
        tr.set_epoch(ep)
        t6ds.set_epoch(ep)
        for i in range(0, 20000, 50):
            v = tr.view_for(i)
            counts[v] += ep == 0
            ex, e6 = tr[i], t6ds[i]
            row = int(tr.rows[i])
            srcs = tr.inputs_for(i)
            ok_cond += int(srcs == t6ds.inputs_for(i))
            ids = ex["input_ids"]
            # the date block is 4 tokens, then each input BO body EO (198), in srcs' order
            good = True
            for j, src in enumerate(srcs):
                body = ids[4 + 198 * j + 1: 4 + 198 * j + 197].numpy()
                arr, off = (S2, off2) if src == "S2" else (S1, off1)
                good &= bool(np.array_equal(body, np.asarray(arr[8 * row + v], dtype=np.int64) + off))
            ok_tok += int(good)
            if v == 0:
                n_v0 += 1
                ok_v0 += int(_same(ex, e6))
            n += 1
    tr.set_epoch(3)
    v3 = [tr.view_for(i) for i in range(200)]
    tr.set_epoch(4)
    v4 = [tr.view_for(i) for i in range(200)]
    views_differ = sum(int(a_ != b_) for a_, b_ in zip(v3, v4))
    record("dihedral examples: each example's inputs are its drawn view's tokens; view-0 examples equal T6's; the "
           "condition draw is T6's; views are drawn uniformly and redrawn each epoch",
           ok_tok == n and ok_v0 == n_v0 and ok_cond == n and counts.min() >= 30 and views_differ > 100,
           f"{ok_tok}/{n} token checks, {ok_v0}/{n_v0} view-0 examples = T6's, {ok_cond}/{n} conditions = T6's, "
           f"view counts epoch 0 {counts.tolist()}, {views_differ}/200 redrawn between epochs 3 and 4")
    # control: view 0's tokens in place of a drawn view k != 0 differ from the example
    tr.set_epoch(0)
    i = next(i for i in range(20000) if tr.view_for(i) != 0)
    row = int(tr.rows[i])
    ex = tr[i]
    srcs = tr.inputs_for(i)
    body = ex["input_ids"][4 + 1: 4 + 197].numpy()
    arr, off = (S2, off2) if srcs[0] == "S2" else (S1, off1)
    ctl = not np.array_equal(body, np.asarray(arr[8 * row + 0], dtype=np.int64) + off)
    record("dihedral control: view 0's tokens in place of the drawn view do not match the example", ctl,
           f"position {i}, view {tr.view_for(i)}")
    # prompts: view k reads row 8 i + k; view 0 equals the main root's prompt
    vd = D.from_config(cfg, "val", dihedral=str(root))
    pv = all(torch.equal(vd.prompt(p_, "S2", view=0), va.prompt(p_, "S2")) for p_ in range(5))
    pk = all(np.array_equal(vd.prompt(p_, "S2", view=3)[5:201].numpy(),
                            np.asarray(S2[8 * int(vd.rows[p_]) + 3], dtype=np.int64) + off2) for p_ in range(5))
    pc = not torch.equal(vd.prompt(0, "S2", view=3), vd.prompt(0, "S2", view=0))
    record("dihedral prompts: view 0 = the main root's prompt; view 3 = the root's row 8 i + 3; they differ (control)",
           pv and pk and pc, f"view 0 equal {pv}, view 3 equal {pk}, views 0 and 3 differ {pc}")


GROUPS = {"overlays": g_overlays, "crossfit": g_crossfit, "defaults": g_defaults, "rfs": g_rfs, "order": g_order, "decode": g_decode, "dihedral": g_dihedral}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(GROUPS))
    ap.add_argument("--out", type=Path, default=Path("/data/enric/reports/benv2/opt/gate.json"))
    a = ap.parse_args()
    t0 = time.time()
    for g in a.only.split(","):
        GROUPS[g]()
    n_fail = sum(r[1] == "FAIL" for r in RESULTS)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(a.out.read_text()) if a.out.exists() else {}
    prev.update({r[0]: {"result": r[1], "detail": str(r[2])} for r in RESULTS})
    prev["_last_run"] = {"groups": a.only, "fails": n_fail, "seconds": round(time.time() - t0, 1),
                         "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    a.out.write_text(json.dumps(prev, indent=1) + "\n")
    print(f"{len(RESULTS) - n_fail}/{len(RESULTS)} pass ({time.time() - t0:.0f} s)")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
