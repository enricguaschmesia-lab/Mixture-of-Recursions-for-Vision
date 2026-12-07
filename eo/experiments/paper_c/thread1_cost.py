# eo/experiments/paper_c/thread1_cost.py
"""Paper C, Thread 1, test C (docs/plans/paper_c_thread1.md, "Tests run for this plan"): what one training micro-batch
of the base's shape costs at three token-table sizes, measured on a workstation card, so that the A100 cost of one
update of the mixture can be read off the temporal pilot's measured A100 step (6.51 s for 16 micro-batches at 81,296
ids, a1_nc_stage.md N3).

The model is the base's shape (`config.json` of the temporal pilot's checkpoint-2960: 29 layers of 576, 9 heads, 3 kv
heads, MLP 1,536, tied table), built at each vocabulary size with random weights: the time of a forward and backward
does not depend on the weights. It trains as pretrain.py trains it: HF's LlamaForCausalLM with `labels` (its loss
upcasts the logits to fp32), sdpa attention, AdamW, mixed precision (fp16 autocast with a grad scaler on the TITAN V,
whose tensor cores stand in for the A100's bf16; fp32 on the GTX Titan X).

Micro-batch kinds (tokens chosen to fit 12 GB; each is timed per token):
    single    2 x 990     a Major TOM scene, every token labelled (the replay's single-date stream)
    temporal  1 x L_T     a four-date location (L_T = 2,788, or the largest that fits), every token labelled
    ben       5 x 410     a BEN v2 example, S2 + S1 + date + label set, labels on the last 8 tokens
    map396    5 x 396     a CloudSen12 crop: S2L2A then the map, labels on the last 197
    p7        1 x 1,605   a PASTIS-7 patch: 7 dated S2L2A blocks then the map, labels on the last 197
    ks        2 x 990     a KuroSiwo view: DEM, 3 x S1GRD, then the map, labels on the last 197
For the task kinds, a second variant computes the head only at the labelled positions ("labelled"), the saving a
gathered head would buy.

Output: one JSON with ms per micro-batch and per token, by kind, vocabulary and variant, peak memory, and the
optimizer step's time per vocabulary. Runs in `.venv`. Nothing here reads data or a checkpoint's weights.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

BASE_CONFIG = Path("/data/enric/runs/pretrain/temporal/vanilla10cltrxnct_20261117_111531/checkpoint-2960/config.json")

KINDS = {  # name: (batch, length, labelled tail; None = every token)
    "single": (2, 990, None),
    "temporal": (1, 2788, None),
    "ben": (5, 410, 8),
    "map396": (5, 396, 197),
    "p7": (1, 1605, 197),
    "ks": (2, 990, 197),
}


def build(vocab: int, device) -> LlamaForCausalLM:
    cfg = json.loads(BASE_CONFIG.read_text())
    cfg.update(vocab_size=vocab, max_position_embeddings=4096, torch_dtype="float32")
    config = LlamaConfig(**{k: v for k, v in cfg.items() if k not in ("architectures", "transformers_version")})
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return LlamaForCausalLM(config).to(device)


def batch(kind: str, vocab: int, device, length: int | None = None, nbatch: int | None = None):
    b, L, tail = KINDS[kind]
    L = length or L
    b = nbatch or b
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(0, vocab - 1, (b, L), generator=g).to(device)
    labels = ids.clone()
    if tail is not None:
        labels[:, : L - tail] = -100
    return ids, labels


def loss_full(model, ids, labels):
    return model(input_ids=ids, labels=labels).loss


def loss_labelled(model, ids, labels):
    h = model.model(input_ids=ids).last_hidden_state            # (b, L, d)
    tgt = labels[:, 1:]
    keep = tgt != -100
    hs = h[:, :-1][keep]                                         # (n, d): the positions whose next token is labelled
    logits = model.lm_head(hs).float()
    return torch.nn.functional.cross_entropy(logits, tgt[keep])


def time_kind(model, opt, scaler, kind, vocab, device, precision, variant, iters, warmup, length=None, nbatch=None):
    ids, labels = batch(kind, vocab, device, length, nbatch)
    fn = loss_full if variant == "full" else loss_labelled
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for i in range(warmup + iters):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=(precision == "fp16")):
            loss = fn(model, ids, labels)
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        torch.cuda.synchronize(device)
        if i >= warmup:
            times.append(time.perf_counter() - t0)
        opt.zero_grad(set_to_none=True)
    ntok = ids.numel()
    ms = 1000 * sum(times) / len(times)
    return {"kind": kind, "vocab": vocab, "variant": variant, "batch": int(ids.shape[0]), "length": int(ids.shape[1]),
            "tokens": int(ntok), "ms_microbatch": ms, "us_per_token": 1000 * ms / ntok,
            "ms_min": 1000 * min(times), "ms_max": 1000 * max(times),
            "peak_gib": torch.cuda.max_memory_allocated(device) / 2 ** 30, "loss": float(loss.detach())}


def time_opt_step(model, opt, scaler, device, iters=5):
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    out = []
    for i in range(iters + 2):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        torch.cuda.synchronize(device)
        if i >= 2:
            out.append(time.perf_counter() - t0)
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
    opt.zero_grad(set_to_none=True)
    return 1000 * sum(out) / len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=["fp16", "fp32"], required=True)
    ap.add_argument("--vocabs", default="81296,85680,161665")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(device)
    rows, opt_ms, notes = [], {}, []
    shape_fit = {}
    # The largest table first, so each kind's shape is fixed by the table that needs the most memory.
    for vocab in sorted([int(v) for v in a.vocabs.split(",")], reverse=True):
        model = build(vocab, device)
        nparam = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0, foreach=True)
        scaler = torch.amp.GradScaler("cuda") if a.precision == "fp16" else None
        for kind in a.kinds.split(","):
            for variant in (["full"] if KINDS[kind][2] is None else ["full", "labelled"]):
                # Shapes are fixed per kind across vocabularies once one fits at the LARGEST table, so the ratios
                # compare like with like: on OOM the batch halves first, then the length shrinks by a quarter.
                length, nbatch = shape_fit.get((kind, variant), (None, None))
                while True:
                    try:
                        r = time_kind(model, opt, scaler, kind, vocab, device, a.precision, variant, a.iters, a.warmup,
                                      length, nbatch)
                        rows.append(r)
                        shape_fit[(kind, variant)] = (r["length"], r["batch"])
                        print(json.dumps(r), flush=True)
                        break
                    except torch.cuda.OutOfMemoryError:
                        opt.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        L = length or KINDS[kind][1]
                        b = nbatch or KINDS[kind][0]
                        if b > 1:
                            nbatch = b // 2
                        elif L > 1024:
                            length = int(L * 0.75)
                        else:
                            notes.append(f"OOM {kind} vocab {vocab} {variant}: skipped")
                            print(notes[-1], flush=True)
                            break
                        notes.append(f"OOM {kind} vocab {vocab} {variant} at {b}x{L}: retry at {nbatch or b}x{length or L}")
                        print(notes[-1], flush=True)
        opt_ms[vocab] = {"ms_optimizer_step": time_opt_step(model, opt, scaler, device), "params": nparam}
        print(json.dumps({"vocab": vocab, **opt_ms[vocab]}), flush=True)
        del model, opt
        torch.cuda.empty_cache()
    out = {"device": name, "precision": a.precision, "torch": torch.__version__, "rows": rows, "optimizer": opt_ms,
           "notes": notes, "iters": a.iters, "warmup": a.warmup}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
