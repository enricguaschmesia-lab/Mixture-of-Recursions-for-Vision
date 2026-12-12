#!/usr/bin/env python
"""Paper C Thread 1, C1.5's test decodes: BEN v2 decoded from PROMPTS ONLY, at view 0 (`.venv`, one GPU).

    python eo/experiments/paper_c/c15t_ben_test.py --config eo_ben/benv2_opt_d8 --checkpoint <ck> --tag <run> \\
        --conditions S2,S1S2 --k 64 --batch 32 --autocast none --init-from <base> --override ben.root=<root> \\
        [--override model_config.vocab_size=85680 --override finetune.regime=full] --out-root <dir> [--role test|val]

This is eo/experiments/bigearthnet/benv2_opt_decode.py's `views` mode at view 0, the decode that wrote S's K = 64 rows
(C1.0): the same model build, prompts, KV-cache check and refusal (eval_ben.refusal), the same batches, and the same
seeds (the batch at offset b0 decodes with seed `--seed` x 1,000,003 + b0, so b0 at the default seed 0: eval_ben.py's
own seeds at its --seed 0). It differs in three ways, so that BEN v2's test split can be decoded before its read:
  - the dataset is PROMPTS-ONLY for every role (BenTokenDataset(prompts_only=True)). It serves prompts and refuses to
    serve a class (classes() raises), so nothing in this process can read a label;
  - the role is `test` (the default), or `val` for the parity checks against benv2_opt_decode.py's arrays;
  - it writes no truth and no score: <out-root>/<tag>/<checkpoint>/<role>_k<K>/<condition>.npz holds rows, greedy,
    marginal, sample_freq and slot_mass; <condition>.json the settings, the KV-cache check, the card and the time.
BEN v2's test labels are not in the token root at all: labels19 holds -1 on every test row (build_ben_index.py). They
are read once, by the test read, from GEO-Bench-2's own files. `--device cpu` exists for the CPU gate only, with --limit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eo" / "scripts"))
from eo.data.ben_dataset import from_config  # noqa: E402
from eo.eval import ben as E  # noqa: E402

ROLES = ("test", "val")
KEYS = ("greedy", "marginal", "sample_freq", "slot_mass")    # what decode_labels returns that is kept, as benv2_opt_decode


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--role", default="test", choices=ROLES)
    ap.add_argument("--conditions", default="S2,S1S2")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--autocast", choices=["none", "fp16", "bf16"], default="none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-from", required=True)
    ap.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None, help="the first N positions of benv2_opt_decode's fixed shuffle")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--expect-gpu", default=None, help="a substring the card's name must hold (e.g. A100)")
    a = ap.parse_args(argv)
    from eval_ben import refusal                    # eo/scripts/eval_ben.py, as benv2_opt_decode imports it
    from eo.finetune.init import build_finetuned

    dev = a.device
    if dev == "cpu":
        if a.limit is None:
            sys.exit("--device cpu is the CPU gate's, with --limit")
        gpu = "cpu"
    else:
        gpu = torch.cuda.get_device_name(0)
        if "TITAN V" in gpu:
            sys.exit("refusing the TITAN V (it stalls under load)")
        if a.expect_gpu and a.expect_gpu not in gpu:
            sys.exit(f"expected {a.expect_gpu}, CUDA returned {gpu}")
    ac = {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}[a.autocast]
    if dev == "cpu" and ac is not None:
        sys.exit("--device cpu decodes at fp32 (--autocast none)")
    model, cfg = build_finetuned(a.config, a.checkpoint, device=dev,
                                 overrides=[f"finetune.init_from={a.init_from}"] + list(a.override))
    probe = from_config(cfg, a.role, condition="S2", gen_s2=None, prompts_only=True)
    idx = probe.index_frame
    if probe.V is not E.layout_of(model):
        sys.exit(f"the config's BEN layout {probe.V.__name__} is not the model's {E.layout_of(model).__name__}")
    if a.role == "test" and (probe.labels19[probe.rows] >= 0).any():
        sys.exit("the token root holds labels for test rows: this decode expects none (build_ben_index.py writes -1)")
    ck_name = Path(a.checkpoint).name
    out = a.out_root / a.tag / ck_name / f"{a.role}_k{a.k}"
    out.mkdir(parents=True, exist_ok=True)
    me = _sha256(Path(__file__))
    for cond in [c for c in a.conditions.split(",") if c]:
        npz = out / f"{cond}.npz"
        if npz.exists():
            print(f"[skip] {npz}")
            continue
        ds = from_config(cfg, a.role, condition=cond, index=idx, gen_s2=None, prompts_only=True)
        dec_order = "any" if getattr(ds, "order", "canonical") == "random" else None
        pos = np.arange(len(ds))
        if a.limit:
            pos = np.sort(np.random.default_rng(0).permutation(len(ds))[: a.limit])
        rows = ds.rows[pos]
        pp0 = ds.prompt_positions(int(pos[0]), cond)
        ppos = (lambda n: None) if pp0 is None else (lambda n: pp0.unsqueeze(0).expand(n, -1).contiguous().to(dev))
        probe_p = torch.stack([ds.prompt(int(p), cond, view=0) for p in pos[:4]]).to(dev)
        cc = E.cache_check(model, probe_p, autocast=ac, position_ids=ppos(probe_p.shape[0]))
        why = refusal(cc, E.CACHE_TOL[a.autocast])
        if why:
            sys.exit(why)
        t0 = time.time()
        acc = {k: [] for k in KEYS}
        for b0 in range(0, len(pos), a.batch):
            bp = pos[b0:b0 + a.batch]
            prompts = torch.stack([ds.prompt(int(p), cond, view=0) for p in bp]).to(dev)
            r = E.decode_labels(model, prompts, k_samples=a.k, greedy=True, seed=a.seed * 1_000_003 + b0,
                                autocast=ac, position_ids=ppos(len(bp)),
                                **({} if dec_order is None else {"order": dec_order}))
            for k in KEYS:
                acc[k].append(r[k])
            if (b0 // a.batch) % 25 == 0:
                print(f"  {a.role} {cond}: {b0 + len(bp)}/{len(pos)} "
                      f"{(b0 + len(bp)) / (time.time() - t0):.1f} patches/s", flush=True)
        res = {k: np.concatenate(v) for k, v in acc.items()}
        why = refusal(cc, E.CACHE_TOL[a.autocast], res)
        if why:
            sys.exit(why)
        np.savez_compressed(npz, rows=rows, **res)
        m = {"mode": "prompts_only", "role": a.role, "view": 0, "condition": cond, "n": int(len(rows)), "k": a.k,
             "batch": a.batch, "seed": a.seed, "rows_sha256": hashlib.sha256(np.ascontiguousarray(rows)).hexdigest(),
             "layout": ds.V.__name__, "source": ds.source, "date": ds.date, "decode_order": dec_order,
             "cache_check": cc, "config": a.config, "checkpoint": a.checkpoint, "init_from": a.init_from,
             "overrides": list(a.override), "vocab_size": int(model.config.vocab_size), "gpu": gpu,
             "autocast": a.autocast, "seconds": round(time.time() - t0, 1), "limit": a.limit,
             "script_sha256": me, "npz_sha256": _sha256(npz)}
        (out / f"{cond}.json").write_text(json.dumps(m, indent=1) + "\n")
        print(f"{a.tag} {ck_name} {a.role} {cond}: {len(rows)} rows x K {a.k}, mean slot mass "
              f"{float(res['slot_mass'].mean()):.4f} ({m['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
