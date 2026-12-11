"""M-A4b: which token goes how deep, drawn on example rows of the tasks, after MoR's Fig. 1 (right) (11 Dec 2026).

Written 2026-12-11 12:06 CET, before any of its numbers (docs plans/paper_c_mor_analyses.md, M-A4b, defined 11 Dec
11:51, amended before this file: see AMENDMENTS). Descriptive: it decides nothing. `.venv`.

  capture-r42  (GPU, GTX Titan X, fp32; one process per save) R42's depths on Read-1's PASTIS-7, CloudSen12, KuroSiwo and
               BEN evaluation sets, which M-A1 could not capture (capture_router needs a learned router). The draw is read
               through the MoR layer's own `rand_override` hook, which sees the uniform draw before topk, and the forward
               stops there. torch.manual_seed(42) at the start of each set; micro-batches in M-A1's order. Written beside
               M-A1's: captures/R42/checkpoint-<N>/fp32/tasks_<set>.npz (depth, draw, cls, input_ids, modality_ids,
               valid, shapes) and .json (depth counts per class).
  gate-r42     (CPU) the draw does not depend on the weights, so R42's depths must be equal at 990, 1980 and 3300 on every
               set, and each depth must hold 1/3 +- 0.01 of the image positions. Control: A42's depths at 990 and 3300
               must differ on at least 3 of the 4 sets. Exit 1 on failure.
  draw         (CPU) the figures and the summary, gated (B1) on the rows: the depth counts per class recomputed from the
               cut rows equal each capture's JSON (M-A1's for A42 and A43, capture-r42's for R42), and the rows' input ids
               are equal across models and saves.
               REVISED 11 Dec, 13:23, after two controls that could not fire, before any figure was read. (1) A roll
               by one position inside a row moves only the ends of the scored run, the map, and those can agree;
               (2) rolling whole rows only permutes depths among rows that each score exactly 197 positions, so the
               totals cannot change. The gate is now on each row's structure: every row's image blocks follow the
               set's pattern (PASTIS seven S2L2A then the map, CloudSen12 S2L2A then the map, KuroSiwo DEM, three
               S1GRD, the map; BEN at least one image block), and its scored positions are exactly the 197 that predict
               the map's cells and EO_MAP (BEN: all after its last image block). Control: the same check on the arrays
               shifted by one position must fail on some row. The counts are still checked equal to the JSON, without
               a control. Blocks are runs of the image and map modalities (1-6, 10) only: BEN's date tokens (modality
               9) come in runs of 2. BEN's evaluation set is drawn with the run's seed, so A43's rows are other rows;
               BEN is drawn for A42 and R42 only.

ROWS. 8 rows of each map task and 4 BEN rows, drawn with default_rng(0) from each set's rows (all models and saves share
them). Models A42, A43, R42 at 990, 1980 and 3300, fp32, plus the time mean over the three saves (B0: one checkpoint is
one draw).

FIGURES (/data/enric/reports/paper_c/mor_meeting/ma4b/figs/):
  ma4b_<set>_<save>.png   each drawn row, each block (the sources in sequence order, then the map) as a 14 x 14 grid
                          coloured by depth (1 light, 2 middle, 3 dark), A42 | A43 | R42 side by side. (The plan's
                          saturation by the router's probability was dropped on 11 Dec, 12:39, after the first PASTIS
                          figure: at the typical probability of about 0.5 it made depth 3 read as depth 2.)
  ma4b_<set>_mean.png     the same rows, each cell's mean depth over the three saves.
  ma4b_<set>_strip.png    MoR's form: the first 2 drawn rows as one strip of tokens coloured by depth, block
                          boundaries marked, one strip per model and save.
SUMMARY (summary.md): per set, model and save, the depth shares of each block role, and over all rows the share of map
cells at the same depth as their source cell against chance (the product of the two marginals).

AMENDMENTS to the plan's text, made before any number:
  * The map's class per cell is not drawn. The map's tokens are codes of the learned map tokenizer (arm b4375_224), not
    classes, so the palette cannot read them; the class maps would need the map sets, whose CloudSen12 evaluation split
    is the test crops that eo/maps/sets.load refuses.
  * The alignment gate (M-A3's G2b on the map's class) is dropped for the same reason. The alignment holds by
    construction: every map in these sets is raster-ordered, 196 cells on the inputs' 14 x 14 grid (printed from the
    SegDataset specs on 11 Dec, 11:57), and SegDataset's gate Z5 holds the map and its inputs to one view.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import groupby
from pathlib import Path

import numpy as np

TREE = os.environ.get("PROBE_TREE", "/data/enric/rcp_mormx/p2/tree_mxg")
CAP = Path("/data/enric/reports/paper_c/mor_meeting/captures")
OUT = Path("/data/enric/reports/paper_c/mor_meeting/ma4b")
R42 = (Path("/data/enric/runs/pretrain/phase3/mxr_m1_s42_20261208_1133"), "eo_mor_mx/r_mx")
SETS = ("pastis", "cloudsen12", "kurosiwo", "ben")
SAVES = (990, 1980, 3300)
MODELS = ("A42", "A43", "R42")
IMAGE_MODS = (1, 2, 3, 4, 5, 6, 10)
N_DRAW = {"pastis": 8, "cloudsen12": 8, "kurosiwo": 8, "ben": 4}
MODNAME = {0: "delim", 1: "S2L2A", 2: "S1GRD", 3: "S1RTC", 4: "DEM", 5: "NDVI", 6: "LULC", 8: "label", 9: "date",
           10: "map"}


class _Stop(Exception):
    pass


def save(path: Path, meta, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.rename(path)
    t = path.with_suffix(".json.part")
    t.write_text(json.dumps(meta) + "\n")
    t.rename(path.with_suffix(".json"))


# ---------------------------------------------------------------- R42's capture (GPU)
def cmd_capture_r42(a):
    import torch
    sys.path.insert(0, TREE)
    sys.path.insert(0, TREE + "/eo/scripts")
    os.chdir(TREE)
    out = CAP / "R42" / f"checkpoint-{a.ckpt}" / "fp32"
    todo = [s for s in SETS if not (out / f"tasks_{s}.json").exists()]
    if not todo:
        return print("skip", out)
    assert torch.cuda.device_count() == 1 and "GTX TITAN X" in torch.cuda.get_device_name(0)
    from eo.scripts.eval_forgetting import build_temporal
    from eo.eval import teacher_forced as TF
    from eo.data import thread1_mix as TM
    from eo.routing import mx_classes as MX
    from verify_mor_mx_eval import compose_cfg
    torch.manual_seed(42)
    model, _, loaded = build_temporal(R42[1], str(R42[0] / f"checkpoint-{a.ckpt}"))
    model.eval()
    layer = TF.find_mor_layers(model)[0]
    assert layer.cfg.mor.rand_router and not hasattr(layer, "mor_router") and layer.eo_table is None
    got = {}

    def grab(w):
        got["w"] = w.detach().float().clone()
        raise _Stop

    layer.rand_override = grab
    sets = TM.build_eval(compose_cfg(R42[1], ["thread1.replay.record=null"]))
    key = MX.MixKey(int(model.config.vocab_size))
    meta0 = {"run": "R42", "run_dir": str(R42[0]), "ckpt": a.ckpt, "precision": "fp32",
             "card": torch.cuda.get_device_name(0), "config": R42[1], "loaded": str(loaded), "tree": TREE,
             "torch": torch.__version__, "how": "rand_override reads the uniform draw; depth = argmax + 1"}
    for s in todo:
        t0 = time.time()
        torch.manual_seed(42)
        ds, shapes = sets[s], []
        acc = {k: [] for k in ("depth", "draw", "cls", "input_ids", "modality_ids", "valid")}
        counts = np.zeros((len(MX.CLASSES), 3), dtype=np.int64)
        with torch.no_grad():
            for i in range(len(ds)):
                mb = {k: ds[i][k] for k in ("input_ids", "attention_mask", "position_ids", "labels", "modality_ids")}
                got.clear()
                try:
                    model.model(**{k: mb[k].cuda() for k in ("input_ids", "attention_mask", "position_ids")})
                except _Stop:
                    pass
                w = got["w"][:, :-1].cpu().numpy()                  # run_pass's frame, positions 0..L-2
                depth = (w.argmax(-1) + 1).astype(np.int8)
                cls = key.position_class(mb["input_ids"], mb["modality_ids"], mb["attention_mask"])[:, :-1].numpy()
                valid = mb["labels"][:, 1:].ne(-100).numpy()
                for d in (1, 2, 3):
                    counts[:, d - 1] += np.bincount(cls[valid & (depth == d)], minlength=len(MX.CLASSES))
                shapes.append(cls.shape)
                for k, v in (("depth", depth), ("cls", cls.astype(np.int8)), ("valid", valid),
                             ("input_ids", mb["input_ids"][:, :-1].numpy().astype(np.int32)),
                             ("modality_ids", mb["modality_ids"][:, :-1].numpy().astype(np.int8))):
                    acc[k].append(v.ravel())
                acc["draw"].append(w.reshape(-1, 3))
        arrays = {k: np.concatenate(v) for k, v in acc.items()}
        save(out / f"tasks_{s}.npz", meta0 | {"set": s, "n_microbatches": len(ds), "seconds": round(time.time() - t0),
             "classes": {MX.CLASSES[c]: counts[c].tolist() for c in range(len(MX.CLASSES)) if counts[c].sum()}},
             shapes=np.array(shapes), **arrays)
        print("R42", a.ckpt, s, len(ds), "micro-batches", round(time.time() - t0), "s", flush=True)


def load(model, ckpt, s):
    """Every array read once into memory: an NpzFile decompresses the whole array at each access."""
    with np.load(CAP / model / f"checkpoint-{ckpt}" / "fp32" / f"tasks_{s}.npz") as z:
        return {k: z[k] for k in z.files}


def cmd_gate_r42(_a):
    checks = []
    for s in SETS:
        z = {c: load("R42", c, s) for c in SAVES}
        eq = all(np.array_equal(z[c]["depth"], z[3300]["depth"]) for c in SAVES)
        img = z[3300]["modality_ids"] > 0
        shares = [float((z[3300]["depth"][img] == d).mean()) for d in (1, 2, 3)]
        checks.append({"set": s, "equal_across_saves": eq, "image_shares": shares,
                       "pass": eq and all(abs(x - 1 / 3) <= 0.01 for x in shares)})
    differ = [s for s in SETS if not np.array_equal(load("A42", 990, s)["depth"], load("A42", 3300, s)["depth"])]
    checks.append({"control": "A42 990 vs 3300 differ", "sets": differ, "pass": len(differ) >= 3})
    ok = all(c["pass"] for c in checks)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate_r42.json").write_text(json.dumps({"time": time.strftime("%F %T"), "pass": ok, "checks": checks},
                                                  indent=1) + "\n")
    for c in checks:
        print("PASS" if c["pass"] else "FAIL", c)
    sys.exit(0 if ok else 1)


# ---------------------------------------------------------------- rows, figures, summary (CPU)
def cut_rows(z):
    """-> list of rows: dict with depth, prob, mods, cls, valid, ids, and blocks [(modality, start)] of 196-runs."""
    rows, off = [], 0
    has_logits = "logits" in z
    for B, L in z["shapes"]:
        n = int(B) * int(L)
        sl = slice(off, off + n)
        d = z["depth"][sl].reshape(B, L)
        if has_logits:
            lg = z["logits"][sl].reshape(B, L, 3).astype(np.float64)
            pr = np.exp(lg - lg.max(-1, keepdims=True))
            pr = np.take_along_axis(pr / pr.sum(-1, keepdims=True), d[..., None].astype(int) - 1, -1)[..., 0]
        else:
            pr = np.ones((B, L))
        m = z["modality_ids"][sl].reshape(B, L)
        for r in range(B):
            blocks, p = [], 0
            for k, g in groupby(m[r].tolist()):
                ln = len(list(g))
                if k in IMAGE_MODS:
                    assert ln == 196, (k, ln)
                    blocks.append((k, p))
                p += ln
            rows.append({"depth": d[r], "prob": pr[r], "mods": m[r], "cls": z["cls"][sl].reshape(B, L)[r],
                         "valid": z["valid"][sl].reshape(B, L)[r], "ids": z["input_ids"][sl].reshape(B, L)[r],
                         "blocks": blocks})
        off += n
    assert off == z["depth"].size
    return rows


PATTERN = {"pastis": [1] * 7 + [10], "cloudsen12": [1, 10], "kurosiwo": [4, 2, 2, 2, 10]}


def rows_ok(s, rows):
    for r in rows:
        mods = [k for k, _ in r["blocks"]]
        v = np.flatnonzero(r["valid"])
        if s == "ben":
            if not mods or v.size == 0 or v.min() < r["blocks"][-1][1] + 196:
                return False
        else:
            if mods != PATTERN[s]:
                return False
            mp = r["blocks"][-1][1]
            if not np.array_equal(v, np.arange(mp - 1, mp + 196)):
                return False
    return True


def counts_of(rows, roll=0):
    """roll: each row takes the depths of row i + roll (the control)."""
    cl = np.concatenate([r["cls"][r["valid"]] for r in rows]).astype(np.int64)
    if roll == 0:
        d = np.concatenate([r["depth"][r["valid"]] for r in rows]).astype(np.int64)
    else:                   # rows differ in length across micro-batches: the next row's scored depths, resized
        nxt = [rows[(i + roll) % len(rows)] for i in range(len(rows))]
        d = np.concatenate([np.resize(q["depth"][q["valid"]], int(r["valid"].sum()))
                            for r, q in zip(rows, nxt)]).astype(np.int64)
    b = np.bincount(cl * 3 + d - 1, minlength=3 * (cl.max() + 1)).reshape(-1, 3)
    return {int(k): b[k].tolist() for k in np.flatnonzero(b.sum(1))}


def json_counts(model, ckpt, s):
    sys.path.insert(0, TREE)
    from eo.routing import mx_classes as MX
    j = json.loads((CAP / model / f"checkpoint-{ckpt}" / "fp32" / f"tasks_{s}.json").read_text())["classes"]
    return {MX.CLASSES.index(k): v for k, v in j.items()}


def block_names(blocks):
    names, seen = [], {}
    for k, _ in blocks:
        seen[k] = seen.get(k, 0) + 1
        names.append(MODNAME.get(k, str(k)) + (f" {seen[k]}" if [b for b, _ in blocks].count(k) > 1 else ""))
    return names


def cmd_draw(_a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    figs = OUT / "figs"
    figs.mkdir(parents=True, exist_ok=True)
    gates, lines = [], [f"# M-A4b, depth on example rows ({time.strftime('%F %T')})", ""]
    base = np.array([[0.80, 0.88, 0.97], [0.35, 0.60, 0.85], [0.05, 0.20, 0.50]])   # depth 1, 2, 3
    cmap = ListedColormap(base)
    for s in SETS:
        models = [m for m in MODELS if not (s == "ben" and m == "A43")]
        R = {(m, c): cut_rows(load(m, c, s)) for m in models for c in SAVES}
        ref = R["A42", 3300]
        same_ids = all(len(R[k]) == len(ref) and all(np.array_equal(a["ids"], b["ids"]) for a, b in zip(R[k], ref))
                       for k in R)
        cnt = {k: counts_of(v) == json_counts(*k, s) for k, v in R.items()}
        struct = all(rows_ok(s, v) for v in R.values())
        z = load("A42", 3300, s)
        shifted = {k: (np.roll(v, 1) if k in ("modality_ids", "valid", "depth", "cls", "input_ids") else v)
                   for k, v in z.items()}
        try:
            ctrl = not rows_ok(s, cut_rows(shifted))
        except AssertionError:
            ctrl = True
        g = {"set": s, "models": models, "same_rows_everywhere": same_ids, "counts_equal_json": all(cnt.values()),
             "rows_structure_ok": struct, "control_shifted_fails": ctrl}
        g["pass"] = same_ids and all(cnt.values()) and struct and ctrl
        gates.append(g)
        print("PASS" if g["pass"] else "FAIL", g, flush=True)
        if not g["pass"]:
            continue
        pick = np.sort(np.random.default_rng(0).choice(len(ref), N_DRAW[s], replace=False))
        # summary numbers over all rows
        lines += [f"## {s} ({len(ref)} rows; drawn {pick.tolist()})", "", "| model | save | block role | depth 1 | 2 | 3 |",
                  "|---|---|---|---|---|---|"]
        for m in models:
            for c in SAVES:
                rows = R[m, c]
                roles = {}
                for r in rows:
                    for nm, (k, p) in zip(block_names(r["blocks"]), r["blocks"]):
                        roles.setdefault(nm, []).append(r["depth"][p:p + 196])
                    out_blk = np.ones(len(r["depth"]), bool)
                    for k, p in r["blocks"]:
                        out_blk[p:p + 196] = False
                    roles.setdefault("outside blocks", []).append(r["depth"][out_blk & (r["mods"] >= 0)])
                for nm, v in roles.items():
                    v = np.concatenate(v)
                    lines.append(f"| {m} | {c} | {nm} | " + " | ".join(f"{(v == d).mean():.3f}" for d in (1, 2, 3)) + " |")
        lines.append("")
        if s != "ben":
            lines += ["Map cell at the same depth as its source cell (all rows), against chance:", "",
                      "| model | save | source block | same depth | chance |", "|---|---|---|---|---|"]
            for m in models:
                for c in SAVES:
                    acc = {}
                    for r in R[m, c]:
                        names = block_names(r["blocks"])
                        mp = [p for (k, p) in r["blocks"] if k == 10][0]
                        md = r["depth"][mp:mp + 196]
                        for nm, (k, p) in zip(names, r["blocks"]):
                            if k != 10:
                                acc.setdefault(nm, ([], []))
                                acc[nm][0].append(md)
                                acc[nm][1].append(r["depth"][p:p + 196])
                    for nm, (a1, b1) in acc.items():
                        a1, b1 = np.concatenate(a1), np.concatenate(b1)
                        chance = sum((a1 == d).mean() * (b1 == d).mean() for d in (1, 2, 3))
                        lines.append(f"| {m} | {c} | {nm} | {(a1 == b1).mean():.3f} | {chance:.3f} |")
            lines.append("")
        # grids per save and the time mean
        widest = max(pick, key=lambda i: len(ref[i]["blocks"]))
        nb = len(ref[widest]["blocks"])
        names = block_names(ref[widest]["blocks"])
        for which in list(SAVES) + ["mean"]:
            fig, ax = plt.subplots(len(pick), nb * len(models), figsize=(0.95 * nb * len(models) + 1, 1.05 * len(pick) + 1),
                                   squeeze=False)
            for ri, row in enumerate(pick):
                for mi, m in enumerate(models):
                    for bi in range(nb):
                        axx = ax[ri, mi * nb + bi]
                        if bi >= len(R[m, SAVES[0]][row]["blocks"]):      # BEN: this row lacks the block
                            axx.axis("off")
                            continue
                        if which == "mean":
                            g_ = np.mean([R[m, c][row]["depth"][R[m, c][row]["blocks"][bi][1]:][:196] for c in SAVES], 0)
                            axx.imshow(g_.reshape(14, 14), cmap="Blues", vmin=0.5, vmax=3.2, interpolation="nearest")
                        else:
                            r = R[m, which][row]
                            k, p = r["blocks"][bi]
                            d = r["depth"][p:p + 196].reshape(14, 14).astype(int)
                            axx.imshow(base[d - 1], interpolation="nearest")
                        axx.set_xticks([])
                        axx.set_yticks([])
                        if ri == 0:
                            axx.set_title(f"{m}\n{names[bi]}" if bi == 0 else names[bi], fontsize=6)
                    ax[ri, 0].set_ylabel(f"row {row}", fontsize=6)
            title = "mean depth over 990, 1980, 3300" if which == "mean" else f"checkpoint-{which}"
            fig.suptitle(f"M-A4b {s}, {title}: depth 1 light, 2 middle, 3 dark", fontsize=8)
            fig.tight_layout()
            fig.savefig(figs / f"ma4b_{s}_{which}.png", dpi=120)
            plt.close(fig)
        # MoR's strip form
        fig, ax = plt.subplots(2 * len(models) * len(SAVES), 1, figsize=(14, 0.32 * 2 * len(models) * len(SAVES) + 1))
        i = 0
        for row in pick[:2]:
            for m in models:
                for c in SAVES:
                    r = R[m, c][row]
                    real = np.flatnonzero(r["mods"] >= 0)
                    ax[i].imshow(r["depth"][None, :].astype(int) - 1, cmap=cmap, vmin=0, vmax=2, aspect="auto",
                                 interpolation="nearest")
                    for k, p in r["blocks"]:
                        ax[i].axvline(p - 0.5, c="r", lw=0.6)
                        ax[i].axvline(p + 195.5, c="r", lw=0.6)
                    ax[i].set_yticks([0], [f"row {row} {m} {c}"], fontsize=6)
                    ax[i].set_xticks([])
                    ax[i].set_xlim(-0.5, real[-1] + 0.5)
                    i += 1
        fig.suptitle(f"M-A4b {s}: the sequence as tokens coloured by depth (1 light, 3 dark); red lines = image block edges",
                     fontsize=8)
        fig.tight_layout()
        fig.savefig(figs / f"ma4b_{s}_strip.png", dpi=120)
        plt.close(fig)
    ok = all(g["pass"] for g in gates)
    (OUT / "gate_rows.json").write_text(json.dumps({"time": time.strftime("%F %T"), "pass": ok, "checks": gates},
                                                   indent=1) + "\n")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("wrote", OUT, "gates", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["capture-r42", "gate-r42", "draw"])
    ap.add_argument("--ckpt", type=int, choices=SAVES)
    a = ap.parse_args()
    {"capture-r42": cmd_capture_r42, "gate-r42": cmd_gate_r42, "draw": cmd_draw}[a.cmd](a)


if __name__ == "__main__":
    main()
