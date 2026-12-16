"""How often the token-choice loop's packed-index bug fires, and what it costs, on trained checkpoints (CPU, fp32).

The bug (router-dense's notes §2.1, 2026-12-15): in passes k >= 1, `select_tokens_and_batch_with_padding` skips rows
with no token at depth >= k + 1, and the loop then reads `top_expert_indices[i]` and `weights[i]` by the PACKED index i
instead of the row `batch_idx`. It misreads iff some skipped row precedes a selected row, i.e. iff the selected rows are
not 0..n-1. A micro-batch "triggers" if that holds at pass 2 or pass 3.

Counting needs only the router's depths: a hook on the select call at pass 2 (index 1) reads them, records both
passes' row sets from them, and stops the forward (no passes 2-3, no head), so a micro-batch costs layer 0 (+ pass 1
for late routing). For triggered micro-batches (up to --full per set), the whole forward is run twice: as is, and with
the router layer's class swapped for a copy of this tree's file indexed by batch_idx; the CE on the labels and the
largest logit difference are recorded.

    python eo/experiments/routing/row_bug_count.py --tag LATE42 --config eo_mor_mx/late_mx \
        --ckpt <run>/checkpoint-3300 --out <dir> [--eval-cap 60] [--train 128] [--full 3]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))

SRC = REPO / "model/mor_model/token_choice_router.py"
BUGGY = ("torch.gather(top_expert_indices[i], dim=0, index=processed_indices)",
         "torch.gather(weights[i], dim=0, index=finished_indices_in_total.view(-1, 1))")


class _Stop(Exception):
    pass


def fixed_cls(tmp: Path):
    src = SRC.read_text()
    for b in BUGGY:
        if src.count(b) != 1:
            raise SystemExit(f"{SRC}: expected the line once: {b}")
        src = src.replace(b, b.replace("[i]", "[batch_idx]"))
    tmp.mkdir(parents=True, exist_ok=True)
    p = tmp / "tcr_batch_idx.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location("tcr_batch_idx", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.MoRLlamaDecoderLayer


def rows_trigger(top: torch.Tensor, k: int):
    sel = [int(r) for r in torch.nonzero((top >= k).any(1)).flatten()]
    return sel != list(range(len(sel))), len(sel), top.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval-cap", type=int, default=60, help="micro-batches per eval set (evenly spaced); 0 = all")
    ap.add_argument("--train", type=int, default=128, help="training micro-batches, evenly spaced over the schedule")
    ap.add_argument("--full", type=int, default=3, help="triggered micro-batches per set run whole, both ways")
    ap.add_argument("--sets", default=None, help="comma list of eval sets (default all) plus 'train'")
    ap.add_argument("--source", default="mixture", choices=("mixture", "e1"),
                    help="mixture: the M2 cell's eval sets and training schedule; e1: a TerraMesh arm's held-out rows "
                         "(teacher_forced.eval_loader, the arm's own config) in micro-batches of --bs (Paper B's runs)")
    ap.add_argument("--bs", type=int, default=4, help="--source e1: rows per micro-batch (A10c trained at 4 x 64)")
    ap.add_argument("--e1-batches", type=int, default=200, help="--source e1: micro-batches read (the first ones)")
    ap.add_argument("--control", action="store_true",
                    help="control that must trigger: depths assigned, row 0 at depth 1, every other row at depth 3")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_grad_enabled(False)

    import verify_mor_mx as V
    from verify_mor_mx_eval import TableForward, compose_cfg
    from eo.scripts.eval_forgetting import build_temporal
    from eo.data import thread1_mix as TM
    from eo.eval import teacher_forced as TF

    V._env()
    model, _, loaded = build_temporal(a.config, a.ckpt, device="cpu")
    model.float().eval()
    layer = TF.find_mor_layers(model)[0]
    table = getattr(layer, "eo_table", None) is not None
    tfw = TableForward(model)
    # the fixed forward: the router file's own switch (mor.token.row_index, from router-attn's fix) when it has one,
    # else a copy of the file indexed by batch_idx
    own = hasattr(layer, "eo_row_index")
    if own and layer.eo_row_index != "packed":
        raise SystemExit(f"{a.config} runs row_index {layer.eo_row_index}; this counts upstream's packed indexing")
    Fixed = None if own else fixed_cls(Path(a.out) / "tmp")
    Orig = type(layer)
    print(a.tag, a.ckpt, loaded.get("load") if isinstance(loaded, dict) else loaded, "table" if table else "", flush=True)

    state = {}
    orig_select = layer.select_tokens_and_batch_with_padding

    def select(*args, **kw):
        idx = kw.get("index")
        if state.get("stop") and idx == 1:
            top = kw["top_expert_indices"]
            state["trig"] = {k: rows_trigger(top, k) for k in (1, 2)}
            raise _Stop
        return orig_select(*args, **kw)

    layer.select_tokens_and_batch_with_padding = select

    ov = None
    if a.control:
        ov = TF.install_override(model, "assign")

    def run(mb, i, stop):
        state.clear()
        state["stop"] = stop
        if ov is not None:
            asg = torch.full(mb["input_ids"].shape, 3, dtype=torch.long)   # DepthOverride: depths 1..n, 0 = router
            asg[0] = 1
            ov.set_assignment(asg)
        try:
            if table or "position_ids" in mb:
                out = tfw(model, mb, i)
            else:                                   # Paper B's E1 rows: no position_ids (the model's own)
                out = model(**{k: mb[k] for k in ("input_ids", "attention_mask")}).logits
        except _Stop:
            return None
        return out

    def ce(logits, labels):
        # router-pos: row by row (the same token mean), so no full-batch fp32 copy of the logits is made (15 Dec: one
        # KuroSiwo micro-batch's full-batch CE took the process to 22 GB beside router-attn's counters)
        tot, cnt = 0.0, 0
        for r in range(logits.shape[0]):
            lb = labels[r, 1:]
            tot += float(torch.nn.functional.cross_entropy(logits[r, :-1].float(), lb, ignore_index=-100,
                                                           reduction="sum"))
            cnt += int((lb != -100).sum())
        return tot / max(cnt, 1)

    def maxdiff(x, y):
        return max(float((x[r] - y[r]).abs().max()) for r in range(x.shape[0]))

    if a.source == "e1":
        import itertools
        cfg = compose_cfg(a.config, ["precision=fp32"])
        _, loader = TF.eval_loader(cfg, num_workers=0, batch_size=a.bs)
        e1 = [{k: v for k, v in b.items() if k in ("input_ids", "attention_mask", "position_ids", "labels",
                                                      "modality_ids")} for b in itertools.islice(iter(loader), a.e1_batches)]
        todo = [("e1", e1)]
    else:
        cfg = compose_cfg(a.config, ["dataloader_num_workers=0", "precision=fp32"])
        sets = dict(TM.build_eval(cfg))
        want = set(a.sets.split(",")) if a.sets else None
        todo = [(n, ds) for n, ds in sets.items() if want is None or n in want]
        if want is None or "train" in want:
            todo.append(("train", V._mixture(a.config)))
    res = {"tag": a.tag, "ckpt": a.ckpt, "config": a.config, "sets": {}}
    for name, ds in todo:
        t0 = time.time()
        n = len(ds)
        cap = a.train if name == "train" else n if name == "e1" else (a.eval_cap or n)
        idxs = sorted(set(np.linspace(0, n - 1, min(cap, n)).round().astype(int).tolist()))
        per, full = [], []
        for i in idxs:
            mb = ds[i]
            if name == "train":
                stream = TM.STREAMS[int(ds.schedule.codes[i])]
            else:
                stream = name
            got = run(mb, i, stop=True)
            tr = state.get("trig")
            if tr is None:      # no row reached pass 2 (all at depth 1): the loop skips, nothing to misread
                tr = {1: (False, 0, mb["input_ids"].shape[0]), 2: (False, 0, mb["input_ids"].shape[0])}
            trig = tr[1][0] or tr[2][0]
            per.append({"i": i, "stream": stream, "rows": int(mb["input_ids"].shape[0]),
                        "sel2": tr[1][1], "sel3": tr[2][1], "trig2": tr[1][0], "trig3": tr[2][0], "trig": trig})
            if trig and sum(1 for f in full if f["stream"] == stream) < a.full:
                lo = run(mb, i, stop=False)
                if own:
                    layer.eo_row_index = "batch"
                else:
                    layer.__class__ = Fixed
                try:
                    lf = run(mb, i, stop=False)
                finally:
                    layer.__class__ = Orig
                    if own:
                        layer.eo_row_index = "packed"
                full.append({"i": i, "stream": stream, "ce_asis": ce(lo, mb["labels"]), "ce_fixed": ce(lf, mb["labels"]),
                             "max_abs_logit": maxdiff(lo, lf)})
                del lo, lf
                print("  full", name, full[-1], flush=True)
        by = {}
        for p in per:
            b = by.setdefault(p["stream"], {"n": 0, "trig": 0, "trig2": 0, "trig3": 0, "rows": 0, "rows_sel2": 0,
                                            "rows_sel3": 0})
            b["n"] += 1
            b["trig"] += p["trig"]
            b["trig2"] += p["trig2"]
            b["trig3"] += p["trig3"]
            b["rows"] += p["rows"]
            b["rows_sel2"] += p["sel2"]
            b["rows_sel3"] += p["sel3"]
        res["sets"][name] = {"of": n, "read": len(idxs), "by_stream": by, "full": full, "seconds": round(time.time() - t0)}
        print(name, json.dumps(res["sets"][name]["by_stream"]), f"{time.time() - t0:.0f}s", flush=True)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / f"{a.tag}_{Path(a.ckpt).name}{'_control' if a.control else ''}.json").write_text(json.dumps(res, indent=1))
    tot = sum(b["trig"] for s in res["sets"].values() for b in s["by_stream"].values())
    nn = sum(b["n"] for s in res["sets"].values() for b in s["by_stream"].values())
    print(f"{a.tag} {Path(a.ckpt).name}: {tot} of {nn} micro-batches trigger", flush=True)


if __name__ == "__main__":
    main()
