#!/usr/bin/env python
"""Paper C Thread 1, C1.4: Merge, S's four seed-42 adapters in one model by TIES, with no training (`.venv`, CPU).

THE RULE (docs/plans/paper_c_thread1.md, C1.4: 3 Dec; its open choices fixed 10 Dec, 14:03, before any C1.4 number)
  inputs   S seed 42 of the four tasks at the saves S's rules picked (ADAPTERS), on N6 final's map base (BASE, 85,680
           ids). BEN's adapter was trained on the same N6 weights at 81,296 ids.
  change   each task's full weight change, (alpha / r) B A, on the 203 adapted matrices (7 in each of 29 layers): one
           vector of 102,629,376 entries a task, not the factors A and B.
  TIES     as its authors released it (prateeky2806/ties-merging, ties_minimal.ipynb: topk_values_mask, resolve_sign with
           "majority", disjoint_merge with "dis-mean"), K = 20% kept and lambda = 1, as the paper sets them, untuned:
             trim    over a task's whole vector of d entries, keep |x| >= the k-th smallest |x|, k = d - int(0.2 d);
                     the rest become 0. The k-th is kept itself, and so is any equal |x|: int(0.2 d) + 1 entries or more
             sign    the sign of the sum of the trimmed vectors; an entry whose sum is 0 takes the majority sign, the
                     sign of the sum of all signs
             merge   the sum of the kept entries that have that sign, over their number (at least 1)
           merged matrix = base + lambda x merged entry.
  rows     BEN's 21 from BEN's adapter; BO_MAP_<task> from its own; the map codes, EO_MAP and the task tokens no task uses
           averaged over the three map adapters; every other row the base's.
Merge is read once, at S's decode (K = 8), and is the baseline that fails if it keeps under 95% of S on any row.

Refused unless every input is what the rule names: the adapters' weights by SHA-256, the base by its extension.json, each
run's recorded rank and alpha, and every tensor an adapter froze equal to the base's bit for bit, so each change is a
change from the same weights.

    python eo/experiments/paper_c/thread1_merge.py --out /data/enric/runs/pretrain/paper_c/t1merge_s42_<stamp>
writes <out>/checkpoint-0/{config.json, generation_config.json, model.safetensors}, <out>/merge.json and <out>/SHA256SUMS:
a whole model at 85,680 ids, decoded like an M arm. Gate T16 (eo/scripts/verify_thread1.py).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eo.data import ben_vocab_nc as BV                         # noqa: E402
from eo.data import map_vocab as MV                            # noqa: E402
from eo.finetune.init import EMBED, _load_state, verify_extension     # noqa: E402

RUNS = Path("/data/enric/runs/pretrain")
BASE = RUNS / "a2_seg/base/b10cltrxnct_n6_ext_map_c_ckpt23680"
ADAPTERS = {                                                   # task: (checkpoint, its weights' SHA-256)
    "ben": (RUNS / "phase6/t1bs_s42_20261205_1312/checkpoint-3756",
            "78970aa95bceb2c5523f1955dbe097b76e8dd44905369c430a647642f4434f97"),
    "pastis": (RUNS / "a2_seg/t1msp7_s42_20261206_1325/checkpoint-851",
               "d6738771bdc92b88d7b9bc535f9e7676b7a3ebb37bbfc76c45136d6938c4204b"),
    "cloudsen12": (RUNS / "a2_seg/t1msc12_s42_20261206_1325/checkpoint-4125",
                   "793952a75c6caab39b87cc3a4f361b6d809730b4d23e7bd58860b216468ea422"),
    "kurosiwo": (RUNS / "a2_seg/t1msks_s42_20261206_1325/checkpoint-2250",
                 "854ef2d8b719459925d1a7405e4ce943c358b0a29e16c7c6a61e925aaf0e8f36")}
KEEP, LAM = 0.20, 1.0
LAY = MV.LAYOUT_C
BEN_ROWS = tuple(int(r) for r in BV.TRAIN_ROWS)                # 81,188 .. 81,208


class Adapter(NamedTuple):
    task: str
    changes: Dict[str, torch.Tensor]                           # "<module>.weight" -> (alpha / r) B A
    rows: Tuple[int, int]                                      # the ids whose rows it trained
    new: torch.Tensor                                          # those rows
    record: Dict


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ TIES

def trim(x: torch.Tensor, keep: float) -> torch.Tensor:
    """topk_values_mask on one task's vector: its largest `keep` share by magnitude, the rest 0."""
    d = x.numel()
    k = d - int(d * keep)
    if k <= 0:                                                 # keep everything (the authors' k would be 0)
        return x.clone()
    thr = x.abs().kthvalue(k).values
    return torch.where(x.abs() >= thr, x, torch.zeros_like(x))


def ties(changes: Sequence[torch.Tensor], keep: float = KEEP) -> Tuple[torch.Tensor, Dict]:
    """The merged vector of one flat vector a task (module docstring, TIES), and what the merge did."""
    t = torch.stack([trim(c.flatten(), keep) for c in changes])
    sign = torch.sign(t.sum(0))
    majority = torch.sign(sign.sum())
    zero = sign == 0
    sign = torch.where(zero, majority, sign)
    kept = torch.where(sign.unsqueeze(0) > 0, t > 0, t < 0)
    n = kept.sum(0)
    merged = (t * kept).sum(0) / n.clamp(min=1).to(t.dtype)
    nz = t != 0
    per_entry = nz.sum(0)
    stats = {"entries": int(t.shape[1]), "majority_sign": float(majority),
             "kept_share": [float(nz[i].float().mean()) for i in range(len(t))],
             "entries_kept_by": {str(j): int((per_entry == j).sum()) for j in range(len(t) + 1)},
             "kept_entries_dropped_by_sign": [int((nz[i] & ~kept[i]).sum()) for i in range(len(t))]}
    return merged, stats


# ------------------------------------------------------------------ the inputs

def load_adapter(task: str, ckpt: Path, base: Dict[str, torch.Tensor], sha256: Optional[str] = None,
                 scale: Optional[float] = None) -> Adapter:
    """One task's adapter as a change from `base` (a state dict at 85,680 ids), after its checks. `scale` overrides
    alpha / r: the gate's control only."""
    wf = ckpt / "model.safetensors"
    got = _sha256(wf)
    if sha256 is not None and got != sha256:
        raise RuntimeError(f"{wf} hashes to {got[:12]}, not S's {sha256[:12]}")
    fi = json.loads((ckpt.parent / "finetune_init.json").read_text())
    lora = fi.get("lora") or {}
    if fi.get("regime") != "lora" or not lora.get("rank"):
        raise RuntimeError(f"{ckpt.parent.name}: regime {fi.get('regime')!r}, not a LoRA fine-tune")
    s = float(lora["alpha"]) / float(lora["rank"]) if scale is None else float(scale)
    state = _load_state(wf)
    table = base[EMBED]
    changes, seen = {}, set()
    for k in state:
        if not k.endswith(".lora_A"):
            continue
        m = k[: -len(".lora_A")]
        a, b, w = state[k], state[f"{m}.lora_B"], state[f"{m}.base.weight"]
        ref = base.get(f"{m}.weight")
        if ref is None or not torch.equal(w, ref):
            raise RuntimeError(f"{ckpt}: {m}'s frozen weight is not the base's: an adapter of other weights")
        if a.shape[0] != int(lora["rank"]):
            raise RuntimeError(f"{ckpt}: {m} has rank {a.shape[0]}, its record says {lora['rank']}")
        changes[f"{m}.weight"] = s * (b @ a)
        seen |= {k, f"{m}.lora_B", f"{m}.base.weight"}
    if len(changes) != int(lora["unique_projections"]):
        raise RuntimeError(f"{ckpt}: {len(changes)} adapted matrices, its record says {lora['unique_projections']}")
    old, new, tail = (state.get(f"model.embed_tokens.{p}") for p in ("old", "new", "tail"))
    lo = old.shape[0]
    hi = lo + new.shape[0]
    want = BEN_ROWS if task == "ben" else (LAY.base_vocab, LAY.total)
    if (lo, hi) != want:
        raise RuntimeError(f"{ckpt}: it trained rows [{lo}, {hi}), {task}'s are [{want[0]}, {want[1]})")
    if not torch.equal(old, table[:lo]) or (tail is not None and not torch.equal(tail, table[hi:hi + tail.shape[0]])):
        raise RuntimeError(f"{ckpt}: its frozen vocabulary rows are not the base's")
    seen |= {f"model.embed_tokens.{p}" for p in ("old", "new", "tail") if f"model.embed_tokens.{p}" in state}
    for k in sorted(set(state) - seen):                        # the norms: frozen too
        if k not in base or not torch.equal(state[k], base[k]):
            raise RuntimeError(f"{ckpt}: {k} is not the base's")
    rec = {"checkpoint": str(ckpt), "weights_sha256": got, "start_weights_sha256": fi.get("weights_sha256"),
           "rank": lora["rank"], "alpha": lora["alpha"], "scale": s, "matrices": len(changes), "rows": [lo, hi],
           "frozen_tensors_equal_base": len(state) - 2 * len(changes) - 1}
    return Adapter(task, changes, (lo, hi), new, rec)


def merged_table(table: torch.Tensor, adapters: Sequence[Adapter]) -> torch.Tensor:
    """The vocabulary rows of the merged model (module docstring, rows)."""
    out = table.clone()
    maps = [a for a in adapters if a.task != "ben"]
    for a in adapters:
        if a.task == "ben":
            out[a.rows[0]:a.rows[1]] = a.new
    if maps:
        lo, hi = maps[0].rows
        out[lo:hi] = torch.stack([a.new for a in maps]).mean(0)
        for a in maps:                                         # each task's own token from its own adapter
            out[LAY.bo(a.task)] = a.new[LAY.bo(a.task) - lo]
    return out


def merge(base: Dict[str, torch.Tensor], adapters: Sequence[Adapter], keep: float = KEEP,
          lam: float = LAM) -> Tuple[Dict[str, torch.Tensor], Dict]:
    """The merged state dict and the merge's record."""
    names: List[str] = sorted(adapters[0].changes)
    if any(sorted(a.changes) != names for a in adapters):
        raise RuntimeError("the adapters change different matrices")
    flat, stats = ties([torch.cat([a.changes[n].flatten() for n in names]) for a in adapters], keep)
    out, at = dict(base), 0
    for n in names:
        w = base[n]
        out[n] = w + lam * flat[at:at + w.numel()].view_as(w)
        at += w.numel()
    if at != flat.numel():
        raise RuntimeError(f"{at} entries written, {flat.numel()} merged")
    out[EMBED] = merged_table(base[EMBED], adapters)
    return out, {"tasks": [a.task for a in adapters], "keep": keep, "lambda": lam, "matrices": len(names), **stats}


def write(out: Path, state: Dict[str, torch.Tensor], base_dir: Path, rec: Dict) -> str:
    """<out>/checkpoint-0 with the base's config, merge.json and SHA256SUMS (the decode job checks the last)."""
    from safetensors.torch import save_file
    ck = out / "checkpoint-0"
    ck.mkdir(parents=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(ck / "model.safetensors"), metadata={"format": "pt"})
    for f in ("config.json", "generation_config.json"):
        shutil.copy2(base_dir / f, ck / f)
    sums = {f: _sha256(ck / f) for f in ("config.json", "generation_config.json", "model.safetensors")}
    (out / "merge.json").write_text(json.dumps({**rec, "weights_sha256": sums["model.safetensors"]}, indent=1) + "\n")
    (out / "SHA256SUMS").write_text("".join(f"{h}  ./checkpoint-0/{f}\n" for f, h in sums.items())
                                    + f"{_sha256(out / 'merge.json')}  ./merge.json\n")
    return sums["model.safetensors"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: a merge is never rewritten")
    t0 = time.time()
    ext = verify_extension(BASE, LAY.total)
    base = _load_state(BASE / ext["weights_file"])
    adapters = []
    for task, (ck, sha) in ADAPTERS.items():
        adapters.append(load_adapter(task, ck, base, sha))
        r = adapters[-1].record
        print(f"{task}: {ck.parent.name}/{ck.name}, rank {r['rank']}, scale {r['scale']:g}, {r['matrices']} matrices, rows "
              f"{r['rows']}; its {r['frozen_tensors_equal_base']} frozen tensors are the base's", flush=True)
    state, rec = merge(base, adapters)
    rec = {"what": __doc__.splitlines()[0], "rule": "TIES, the authors' released code: K = 20% kept, lambda = 1 (module "
           "docstring)", "base": {"path": str(BASE), "weights_sha256": ext["weights_sha256"]},
           "adapters": {x.task: x.record for x in adapters}, **rec,
           "code_sha256": _sha256(Path(__file__)), "torch": torch.__version__,
           "written": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    sha = write(a.out, state, BASE, rec)
    print(f"merged {rec['entries']:,} entries: kept shares {[round(x, 4) for x in rec['kept_share']]}, entries kept by "
          f"0..4 tasks {rec['entries_kept_by']}, dropped by sign {rec['kept_entries_dropped_by_sign']}; majority sign "
          f"{rec['majority_sign']:+.0f}")
    print(f"wrote {a.out}/checkpoint-0: weights {sha} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
