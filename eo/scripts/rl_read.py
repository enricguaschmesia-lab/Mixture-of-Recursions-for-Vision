#!/usr/bin/env python
"""Paper C flagship 2: decode a save of an RL run, and score decodes (docs/plans/paper_c_rl.md R1's RL12, R2's reads).
`.venv`; `decode` on one GPU (never the TITAN V without a watchdog) or the CPU.

    # K label blocks per input, in view 0, the conditions' registry order (the reads' prompts: eo/eval/ben)
    python eo/scripts/rl_read.py decode --save <checkpoint> --out <path without suffix> \
        (--rows <row file> | --role train_dev | --role val) [--conditions S2,S1S2] [--k 8] [--seed 0] [--autocast bf16]
    # macro F1 per condition: the vote at 0.5 of the K samples, and the mean of the single samples (K = 1)
    python eo/scripts/rl_read.py score <npz> [<npz> ...]

`decode` writes <out>.npz (rows, cond, truth, sets, emitted; condition-major, rows in the order given) and <out>.json
(the save's weights SHA-256, the rows' source and SHA-256, K, the seed rule, the card, the KV-cache check, the scores).
Seeds: condition g's batch b decodes with eo.rl.sample.micro_seed(seed, b, g), so two seeds give independent decodes of
the same inputs (RL12's SE). The data are the RL overlay's (its ben.* keys, so the date input and the lattice); the
prompts are view 0's in registry order, as every read's. `scores` is a hard vote of sampled sets: RL12's own measure.

O7'S READ (R2, 2026-12-04; gate RL22 in eo/scripts/verify_rl.py). R2's S_dev and the val reads are O7's read, not `scores`:
macro F1 (torchmetrics' definition, eo/eval/ben.f1_macro_tm) of the Rao-Blackwellized marginal averaged over the K paths,
strictly above 0.5 (`o7_read`; benv2_opt_read.py reads it as I.macro(y, marginal > 0.5)), of a decode made as O7 made
its own: eo/scripts/eval_ben.py, unchanged, at bf16 autocast, seed 0, batch 64, view 0, on an A100, under O7's config
(eo_ben/benv2_opt_d8). Train-dev is the role `train_dev` of that config plus `+ben.train_dev=<row file>`:

    # S_dev of each save's train-dev decode (eval_ben's <out-root>/<tag>/<checkpoint>/train_dev/), each decode checked
    python eo/scripts/rl_read.py sdev <dir> [<dir> ...] [--json OUT]
    # R2's selection and go/no-go on train-dev (docs/plans/paper_c_rl.md R2), from kit/jobs/r2_grid.sh's stamp dirs
    python eo/scripts/rl_read.py r2read <stamp dir> [<stamp dir> ...] --noise <the noise floor's tdev dir> [--json OUT]

R2'S SELECTION (`r2read`, the plan's rule, written before any grid number): each RL run's record is checked and its KL
guard recounted from its log (eo/rl/rloo.recount_kl_guard; the trip must be the one the run recorded); its candidates are
its saves before the trip, all five without one. m = max(0.5, 2 d0) from the start's two train-dev decodes (seeds 0 and
1). Over the beta = 0.05 runs' candidates: the highest S_dev; every cell within m of it ties with it; ties go to the
lower LR, then the earlier save. Go iff the selected cell's S_dev >= the start's (seed 0) + m. It names the edge run (an
LR beyond 3e-5 or 3e-4 when the selection sits there and that LR is not yet read; once read, the selection runs over the
union) first, and then the beta = 0.2 rerun, when the selected cell's run tripped the guard: one run at the LR the
selection sits at, nothing beyond it. Once read, the selected cell and its candidate saves are pooled (settled 13:00 on
4 Dec): the highest S_dev, cells within m tie, ties to the earlier save, then to beta = 0.2. Val is never read here.

R2'S VAL READ (`r2val`, only after the go; the plan's rule, written before any val number): kit/jobs/r2_val.sh decodes
RL's selected save and controls A and B at its update at K = 1, 8 and 64, and the start at K = 1, each K its own decode
at seed 0 by O7's decoders; `val_read` checks each against O7's stored decodes' rows and settings and reads it by O7's
rule. (P) iff at K = 8 or K = 64, on the less favourable row, RL >= O4b + 1.0 and RL beats controls A and B by >= 0.5,
both at that same K (`r2_val_rule`; O4b's reads recomputed from O7's stored decodes). K = 1 is read beside.

    python eo/scripts/rl_read.py r2val <stamp dir>/val --r2read <r2read's json> [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))

BASE = "/data/enric/runs/pretrain/a4_ben/base/b10cltrxnct_ckpt2960"
N_CLS = 19
# O7's read (module docstring): its stored decodes of O4b seed 42, the token root's index, R2's train-dev rows
OPT = Path("/data/enric/reports/benv2/opt")
O4B42 = "a4bo4_s42_20261201_1430"
TOK = Path("/data/enric/data/geobench2/benv2/tok")
TRAIN_DEV = Path("/data/enric/reports/paper_c/rl/train_dev_rows.npy")
DECODE_CONFIG = "eo_ben/benv2_opt_d8"          # O7's own config; train-dev through +ben.train_dev
CONDS = ("S2", "S1S2")
DECODE_RECORD = "r2_decode.json"               # the job's record beside each decode: the seed, the batch, the command


def o7_read(truth, marginal) -> float:
    """O7's read, in points: macro F1 as torchmetrics computes it (f1_macro_tm) of the Rao-Blackwellized marginal strictly
    above 0.5 (eo/experiments/bigearthnet/benv2_opt_read.py: I.macro(y, s > 0.5), s the marginal in float64)."""
    from eo.eval.ben import f1_macro_tm
    y = np.asarray(truth).astype(bool)
    s = np.asarray(marginal).astype(np.float64)
    if y.shape != s.shape or y.ndim != 2 or y.shape[1] != N_CLS:
        raise ValueError(f"truth {y.shape} and marginal {s.shape} must both be (N, {N_CLS})")
    return 100 * f1_macro_tm(y, s > 0.5)["macro_f1"]


def o7_stored(k: int, cond: str) -> Path:
    """O7's stored val decode of O4b seed 42's checkpoint-3756, view 0: K = 8 by eval_ben.py, K = 64 by
    benv2_opt_decode.py views --subdir k64 (both bf16, seed 0, batch 64, on an A100)."""
    ck = OPT / ("val" if k == 8 else "decodes") / O4B42 / "checkpoint-3756"
    if k == 8:
        return ck / "val" / f"{cond}.npz"
    if k == 64:
        return ck / "k64" / f"{cond}.npz"
    raise ValueError(f"O7 stored K = 8 and K = 64 only, not {k}")


def index_masks(rows) -> np.ndarray:
    """The token root's labels of index rows `rows` (labels19.npy: multi-hot, -1 on the unlabelled test rows), (n, 19)
    bool. Read straight from the file, not through the dataset class, so it cross-checks the decode's stored truth."""
    y = np.load(TOK / "labels19.npy")[np.asarray(rows, dtype=np.int64)]
    if y.shape[1:] != (N_CLS,) or (y < 0).any() or not np.isin(y, (0, 1)).all():
        raise ValueError("rows that are not labelled multi-hot (a test row?)")
    return y.astype(bool)


def tdev_read(d: Path, rows_file: Path = TRAIN_DEV) -> dict:
    """O7's read of one save's train-dev decode, `d` = eval_ben.py's <out-root>/<tag>/<checkpoint>/train_dev/. Refuses
    (ValueError) unless, in both conditions: the rows are the train-dev file's, in its order; the truth is the index's
    labels; eval_ben recorded K = 8, bf16, an A100, no limit, no wrong input, O7's config and exactly one
    +ben.train_dev=<...>/train_dev_rows.npy; its own headline equals this read to 1e-9; and the job's record beside it
    (<checkpoint>/r2_decode.json) names seed 0 or 1 and batch 64. Returns each condition's read, S_dev (their mean), the
    seed and the save's weights SHA-256."""
    from eo.data.ben_dataset import load_train_dev
    d = Path(d)
    rows = load_train_dev(rows_file)
    truth_idx = index_masks(rows)
    rec_p = d.parent / DECODE_RECORD
    if not rec_p.exists():
        raise ValueError(f"{rec_p}: the job's decode record is missing")
    rec = json.loads(rec_p.read_text())
    if int(rec.get("batch", -1)) != 64 or int(rec.get("seed", -1)) not in (0, 1) or rec.get("autocast") != "bf16" \
            or int(rec.get("k", -1)) != 8:
        raise ValueError(f"{rec_p}: not O7's settings (batch 64, bf16, K = 8, seed 0 or 1): {rec}")
    out = {"dir": str(d), "seed": int(rec["seed"]), "save_weights_sha256": rec.get("save_weights_sha256")}
    for cond in CONDS:
        p = d / f"{cond}.npz"
        z = np.load(p)
        js = json.loads(p.with_suffix(".json").read_text())
        if not np.array_equal(z["rows"], rows):
            raise ValueError(f"{p}: rows are not {rows_file}'s")
        if not np.array_equal(z["truth"].astype(bool), truth_idx):
            raise ValueError(f"{p}: the truth is not the index's labels")
        if not np.array_equal(z["input_rows"], rows):
            raise ValueError(f"{p}: a wrong-input decode")
        td = [o for o in js.get("overrides", []) if o.startswith("+ben.train_dev=")]
        bad = [k for k, ok in (("condition", js.get("condition") == cond), ("n", js.get("n") == len(rows)),
                               ("k", js.get("k") == 8), ("autocast", js.get("autocast") == "bf16"),
                               ("gpu", "A100" in str(js.get("gpu"))), ("limit", js.get("limit") is None),
                               ("wrong_input", js.get("wrong_input") is False), ("config", js.get("config") == DECODE_CONFIG),
                               ("train_dev", len(td) == 1 and Path(td[0].split("=", 1)[1]).name == rows_file.name))
               if not ok]
        if bad:
            raise ValueError(f"{p.with_suffix('.json')}: not O7's decode of train-dev ({bad})")
        r = o7_read(z["truth"], z["marginal"])
        if abs(r - 100 * js["marginal_macro_f1_at_0.5"]) > 1e-9:
            raise ValueError(f"{p}: this read {r} and eval_ben's own {100 * js['marginal_macro_f1_at_0.5']} differ")
        out[cond] = r
    out["S_dev"] = (out["S2"] + out["S1S2"]) / 2
    return out


VAL_RECORD = "r2_val.json"                     # kit/jobs/r2_val.sh's record beside each val decode
VAL_UNITS = ("rl", "ctlA", "ctlB", "start")    # r2_val.sh's labels: RL's selected save, controls A and B, the start
VAL_K = {"rl": (1, 8, 64), "ctlA": (1, 8, 64), "ctlB": (1, 8, 64), "start": (1,)}


def val_read(d: Path, k: int) -> dict:
    """O7's read of one save's val decode at K = k (kit/jobs/r2_val.sh): `d` = eval_ben.py's
    <out-root>/<tag>/<checkpoint>/val/ (K = 1, 8) or benv2_opt_decode.py's <out-root>/<tag>/<checkpoint>/k64/ (K = 64).
    Refuses (ValueError) unless the job's record beside it (r2_val.json) names seed 0, batch 64, bf16, view 0, this K,
    the role val and O7's config, and, in both conditions: the rows are O7's stored decode's (val, in its order), the truth
    is the index's labels, the decoder recorded K = k, bf16, an A100, no limit, O7's config and O7's overrides (eval_ben:
    ben.root and ben.dihedral, no wrong input; views: ben.root, a dihedral root, view 0), and its own headline equals
    this read to 1e-9. Returns each condition's read and the record's save and weights SHA-256."""
    d = Path(d)
    rec_p = d / VAL_RECORD
    if not rec_p.exists():
        raise ValueError(f"{rec_p}: the job's val record is missing")
    rec = json.loads(rec_p.read_text())
    if (int(rec.get("seed", -1)) != 0 or int(rec.get("batch", -1)) != 64 or rec.get("autocast") != "bf16"
            or int(rec.get("k", -1)) != k or int(rec.get("view", -1)) != 0 or rec.get("role") != "val"
            or rec.get("config") != DECODE_CONFIG):
        raise ValueError(f"{rec_p}: not R2's val settings (seed 0, batch 64, bf16, view 0, K = {k}, val, "
                         f"{DECODE_CONFIG}): {rec}")
    out = {"dir": str(d), "k": k, "label": rec.get("label"), "save": rec.get("save"),
           "save_weights_sha256": rec.get("save_weights_sha256")}
    for cond in CONDS:
        p = d / f"{cond}.npz"
        z = np.load(p)
        js = json.loads(p.with_suffix(".json").read_text())
        ref_rows = np.load(o7_stored(64 if k == 64 else 8, cond))["rows"]
        if not np.array_equal(z["rows"], ref_rows):
            raise ValueError(f"{p}: the rows are not O7's val rows")
        if not np.array_equal(z["truth"].astype(bool), index_masks(z["rows"])):
            raise ValueError(f"{p}: the truth is not the index's labels")
        keys = sorted(o.split("=", 1)[0] for o in js.get("overrides", []))
        common = [("condition", js.get("condition") == cond), ("n", js.get("n") == len(ref_rows)),
                  ("k", js.get("k") == k), ("autocast", js.get("autocast") == "bf16"),
                  ("gpu", "A100" in str(js.get("gpu"))), ("limit", js.get("limit") is None),
                  ("config", js.get("config") == DECODE_CONFIG)]
        if k == 64:
            spec = [("mode", js.get("mode") == "views"), ("view", js.get("view") == 0), ("overrides", keys == ["ben.root"]),
                    ("d8_root", bool(js.get("d8_root")))]
        else:
            spec = [("wrong_input", js.get("wrong_input") is False), ("overrides", keys == ["ben.dihedral", "ben.root"]),
                    ("input_rows", "input_rows" in z.files and np.array_equal(z["input_rows"], z["rows"]))]
        bad = [n for n, ok in common + spec if not ok]
        if bad:
            raise ValueError(f"{p.with_suffix('.json')}: not O7's val decode at K = {k} ({bad})")
        r = o7_read(z["truth"], z["marginal"])
        if abs(r - 100 * js["marginal_macro_f1_at_0.5"]) > 1e-9:
            raise ValueError(f"{p}: this read {r} and the decoder's own {100 * js['marginal_macro_f1_at_0.5']} differ")
        out[cond] = r
    return out


def o4b_val() -> dict:
    """O4b seed 42's stored val reads from O7 (the rule's reference), recomputed from its decodes: {K: {cond: read}}."""
    out = {}
    for k in (8, 64):
        out[k] = {}
        for cond in CONDS:
            z = np.load(o7_stored(k, cond))
            out[k][cond] = o7_read(z["truth"], z["marginal"])
    return out


def r2_val_rule(rl: dict, ctl_a: dict, ctl_b: dict, o4b: dict) -> dict:
    """R2's rule on val (the plan's R2, written before any number), on the less favourable row: at each K of 8 and 64,
    condition 1 is min over S2 and S1+S2 of (RL - O4b) >= 1.0, condition 2 is min over the rows of (RL - control A) >= 0.5
    and of (RL - control B) >= 0.5. (P) iff both hold at the same K, at K = 8 or at K = 64; else (F). Each argument is
    {K: {cond: read}}. Beside (F), per K: control B within 0.5 (sharpening), control A within 0.5 (more fine-tuning),
    RL below its start (O4b)."""
    by_k = {}
    for k in (8, 64):
        m = {n: min(rl[k][c] - ref[k][c] for c in CONDS) for n, ref in (("o4b", o4b), ("A", ctl_a), ("B", ctl_b))}
        c1, c2 = m["o4b"] >= 1.0, m["A"] >= 0.5 and m["B"] >= 0.5
        by_k[k] = {"rl_minus_o4b": m["o4b"], "rl_minus_A": m["A"], "rl_minus_B": m["B"], "condition_1": c1,
                   "condition_2": c2, "pass": c1 and c2, "B_within_0.5": m["B"] < 0.5, "A_within_0.5": m["A"] < 0.5,
                   "below_start": m["o4b"] < 0.0}
    passing = [k for k in (8, 64) if by_k[k]["pass"]]
    return {"by_k": by_k, "passing_k": passing, "verdict": "P" if passing else "F"}


def scores(truth: np.ndarray, sets: np.ndarray) -> dict:
    from eo.eval.ben import f1_macro_tm
    vote = 2 * sets.sum(1) > sets.shape[1]
    single = [100 * f1_macro_tm(truth, sets[:, k])["macro_f1"] for k in range(sets.shape[1])]
    return {"n": int(len(truth)), "k": int(sets.shape[1]), "vote_macro_f1": 100 * f1_macro_tm(truth, vote)["macro_f1"],
            "single_macro_f1_mean": float(np.mean(single)), "mean_labels_per_sample": float(sets.sum(-1).mean())}


def cmd_decode(a) -> int:
    import torch
    from eval_ben import refusal
    from eo.data.ben_dataset import from_config, load_train_dev
    from eo.eval import ben as E
    from eo.finetune.init import _weights, build_finetuned
    from eo.rl import reward as RW
    from eo.rl.sample import micro_seed, sample_ben
    out = Path(a.out)
    if out.with_suffix(".npz").exists():
        sys.exit(f"{out.with_suffix('.npz')} exists: a decode is written once")
    if (a.rows is None) == (a.role is None):
        sys.exit("give exactly one of --rows and --role")
    dev_name = "cpu"
    if torch.cuda.is_available():
        dev_name = torch.cuda.get_device_name(0)
        if "TITAN V" in dev_name and not a.allow_titan_v:
            sys.exit("refusing the TITAN V (it stalls under load) without --allow-titan-v, which only a runner with a "
                     "power watchdog passes")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ac = {"none": None, "bf16": torch.bfloat16}[a.autocast]
    conds = a.conditions.split(",")
    ovr = [f"finetune.init_from={a.init_from}", f"finetune.continue_from={a.save}", "learning_rate=0",
           "rl.counts=null", "rl.counts_sha256=null"] + list(a.override)
    model, cfg = build_finetuned(a.config, a.save, device=device, overrides=ovr)
    if a.rows is not None:
        rows = load_train_dev(a.rows)
        ds = from_config(cfg, "train", rows=rows, max_length=cfg.max_length)
        src = {"rows": str(a.rows), "rows_sha256": RW.sha256_file(a.rows)}
    else:
        ds = from_config(cfg, a.role, max_length=cfg.max_length)
        src = {"role": a.role}
        if a.role == "train_dev":
            src["train_dev_sha256"] = RW.sha256_file(str(cfg.ben.train_dev))
    bv = E.layout_of(model)
    if ds.V is not bv:
        sys.exit("layout mismatch")
    pos = np.arange(len(ds))
    if a.limit:
        pos = np.sort(np.random.default_rng(0).permutation(len(ds))[: a.limit])
    t0 = time.time()
    R_rows, R_cond, R_truth, R_sets, R_em, checks = [], [], [], [], [], {}
    for gi, c in enumerate(conds):
        pp = ds.prompt_positions(0, c)
        probe = torch.stack([ds.prompt(int(p), c) for p in pos[:4]]).to(device)
        ppos4 = None if pp is None else pp.unsqueeze(0).expand(len(probe), -1).contiguous().to(device)
        cc = E.cache_check(model, probe, autocast=ac, position_ids=ppos4)
        why = refusal(cc, E.CACHE_TOL[a.autocast])
        if why:
            sys.exit(why)
        checks[c] = cc
        for bi, b0 in enumerate(range(0, len(pos), a.batch)):
            pb = pos[b0: b0 + a.batch]
            prompts = torch.stack([ds.prompt(int(p), c) for p in pb]).to(device)
            ppos = None if pp is None else pp.unsqueeze(0).expand(len(pb), -1).contiguous().to(device)
            s = sample_ben(model, prompts, k=a.k, seed=micro_seed(a.seed, bi, gi), autocast=ac, position_ids=ppos)
            R_sets.append(s["sets"].cpu().numpy())
            R_em.append(s["emitted"].cpu().numpy().astype(np.int8))
            R_rows.append(ds.rows[pb])
            R_cond += [c] * len(pb)
            R_truth.append(RW.masks_to_bool([sum(1 << x for x in ds.classes(int(ds.rows[p]))) for p in pb]))
        print(f"{c}: {len(pos)} inputs ({time.time() - t0:.0f} s)", flush=True)
    rows, cond, truth = np.concatenate(R_rows), np.array(R_cond), np.concatenate(R_truth)
    sets, em = np.concatenate(R_sets), np.concatenate(R_em)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), rows=rows, cond=cond, truth=truth, sets=sets, emitted=em)
    doc = {"what": "Paper C flagship 2: a decode of an RL run's save (eo/scripts/rl_read.py decode)",
           "save": str(a.save), "save_weights_sha256": RW.sha256_file(_weights(Path(a.save))),
           "init_from": str(a.init_from), "config": a.config, "overrides": ovr, **src, "conditions": conds,
           "view": 0, "k": a.k, "seed": a.seed, "seed_rule": "eo.rl.sample.micro_seed(seed, batch index, condition index)",
           "batch": a.batch, "autocast": a.autocast, "device": dev_name, "host": socket.gethostname(), "limit": a.limit,
           "cache_check": checks, "scores": {c: scores(truth[cond == c], sets[cond == c]) for c in conds},
           "seconds": round(time.time() - t0, 1), "npz_sha256": RW.sha256_file(out.with_suffix(".npz")),
           "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    out.with_suffix(".json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps({k: doc[k] for k in ("save", "conditions", "k", "seed", "scores", "seconds")}, default=str))
    return 0


def cmd_score(a) -> int:
    for f in a.npz:
        z = np.load(f)
        cond = z["cond"].astype(str)
        print(json.dumps({"decode": str(f), **{c: scores(z["truth"][cond == c].astype(bool), z["sets"][cond == c].astype(bool))
                                                 for c in sorted(set(cond))}}))
    return 0


def cmd_sdev(a) -> int:
    res = [tdev_read(Path(d), Path(a.rows)) for d in a.dirs]
    for r in res:
        print(f"S_dev {r['S_dev']:.4f}  (S2 {r['S2']:.4f}, S1+S2 {r['S1S2']:.4f}; seed {r['seed']})  {r['dir']}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0


# ------------------------------------------------------------------ R2's selection (docs/plans/paper_c_rl.md R2)

GRID = (3e-5, 1e-4, 3e-4)
EDGE = {3e-5: 1e-5, 3e-4: 1e-3}                 # the selection at a grid edge -> the one LR beyond it
R2_STEPS, R2_SAVE, R2_GUARD, R2_WINDOW = 562, 140, 1.0, 10
R2_START_SHA = "e4fc7481856fbc08186ae44bdc317edc76cd846cd7bd216a284e3c7582e7bcac"
R2_COUNTS_SHA = "4c407f24315e2d96ead5e706844f9940f8957d25f324b847aa94433f365530e1"
R2_TD_SHA = "25770c2150a0f3e669067336e6686db64a99b9ee21a027a00861874c10261922"


def parse_label(label: str):
    """'lr3e-5' -> (3e-5, 0.05); 'lr3e-4b02' -> (3e-4, 0.2) (kit/jobs/r2_grid.sh's labels)."""
    if not label.startswith("lr"):
        raise ValueError(f"label {label!r} is not lr<LR>[b02]")
    body = label[2:]
    beta = 0.05
    if body.endswith("b02"):
        body, beta = body[:-3], 0.2
    lr = float(body)
    if lr not in GRID + tuple(EDGE.values()):
        raise ValueError(f"label {label!r}: LR {lr} is not R2's grid or edge")
    return lr, beta


def noise_floor(tdev_dir: Path, rows_file: Path = TRAIN_DEV) -> dict:
    """The start's two train-dev reads (seeds 0 and 1) -> d0, m and the start's S_dev (seed 0)."""
    s0 = tdev_read(Path(tdev_dir) / "start_s0/checkpoint-3756/train_dev", rows_file)
    s1 = tdev_read(Path(tdev_dir) / "start_s1/checkpoint-3756/train_dev", rows_file)
    if (s0["seed"], s1["seed"]) != (0, 1) or {s0["save_weights_sha256"], s1["save_weights_sha256"]} != {R2_START_SHA}:
        raise ValueError("the noise floor's decodes are not the start at seeds 0 and 1")
    d0 = abs(s0["S_dev"] - s1["S_dev"])
    return {"start_S_dev": s0["S_dev"], "start_S_dev_seed1": s1["S_dev"], "d0": d0, "m": max(0.5, 2 * d0),
            "start": {k: s0[k] for k in ("S2", "S1S2", "S_dev")}}


def read_run(stamp_dir: Path, label: str, rows_file: Path = TRAIN_DEV) -> dict:
    """One RL run of R2 from its stamp dir: the record checked, the KL guard recounted, each candidate save's S_dev."""
    from eo.rl import rloo as RO
    lr, beta = parse_label(label)
    rd = Path(stamp_dir) / "runs" / label
    rec = json.loads((rd / "rl_record.json").read_text())
    bad = [k for k, ok in (("learning_rate", abs(rec["learning_rate"] - lr) <= 1e-15), ("beta", rec["beta"] == beta),
                           ("kl_guard", rec.get("kl_guard") == R2_GUARD), ("window", rec.get("kl_guard_window") == R2_WINDOW),
                           ("control", rec["control"] is None), ("k", rec["k"] == 8), ("seed", rec["seed"] == 42),
                           ("max_steps", rec["max_steps"] == R2_STEPS), ("precision", rec["precision"] == "fp32"),
                           ("start", rec["counts_record"]["start_weights_sha256"] == R2_START_SHA),
                           ("counts", rec["counts_sha256"] == R2_COUNTS_SHA), ("train_dev", rec["train_dev_sha256"] == R2_TD_SHA))
           if not ok]
    if bad:
        raise ValueError(f"{rd}: the run's record differs from R2's unit {label} in {bad}")
    lines = [json.loads(x) for x in (rd / "rl_updates.jsonl").read_text().splitlines() if x.strip()]
    rc = RO.recount_kl_guard(lines, R2_GUARD, R2_WINDOW)
    dev = max(abs(a - d["kl_guard_stat"]) / max(abs(a), 1e-30) for a, d in zip(rc["G"], lines))
    if dev > 1e-9:
        raise ValueError(f"{rd}: the log's G_t and its recount differ by {dev:.2e} (relative)")
    trip = rc["tripped_at"]
    gpath = rd / "kl_guard.json"
    if gpath.exists():
        g = json.loads(gpath.read_text())
        if trip is None or int(g["tripped_at_update"]) != trip or g["statistic"] != lines[trip - 1]["kl_guard_stat"]:
            raise ValueError(f"{rd}: kl_guard.json says update {g['tripped_at_update']}, the recount {trip}")
    elif trip is not None:
        raise ValueError(f"{rd}: the recount trips at {trip}, and the run recorded no trip")
    last = trip if trip is not None else R2_STEPS
    if [d["update"] for d in lines] != list(range(1, last + 1)):
        raise ValueError(f"{rd}: the log holds updates {lines[0]['update']}..{lines[-1]['update']}, not 1..{last}")
    saves = list(range(R2_SAVE, trip, R2_SAVE)) if trip is not None else [140, 280, 420, 560, 562]
    tdev = Path(stamp_dir) / "tdev" / label
    found = sorted(int(p.name.split("-")[1]) for p in tdev.glob("checkpoint-*")) if tdev.exists() else []
    if [u for u in found if u not in saves]:
        raise ValueError(f"{tdev}: decodes of saves {[u for u in found if u not in saves]}, which are not candidates")
    cells = []
    for u in saves:
        r = tdev_read(tdev / f"checkpoint-{u}" / "train_dev", rows_file)
        dr = json.loads((tdev / f"checkpoint-{u}" / DECODE_RECORD).read_text())
        if r["seed"] != 0 or dr.get("label") != label or not str(dr.get("save", "")).endswith(f"_{label}_s42_{Path(stamp_dir).name}/checkpoint-{u}"):
            raise ValueError(f"{tdev}/checkpoint-{u}: not this run's save at seed 0 ({dr.get('save')}, seed {r['seed']})")
        cells.append({"label": label, "lr": lr, "beta": beta, "update": u, "S2": r["S2"], "S1S2": r["S1S2"],
                      "S_dev": r["S_dev"], "G": rc["G"][u - 1], "save_weights_sha256": r["save_weights_sha256"]})
    kl = [d["kl"] for d in lines]
    return {"label": label, "lr": lr, "beta": beta, "stamp_dir": str(stamp_dir), "trip": trip, "cells": cells,
            "G_at_saves": {u: rc["G"][u - 1] for u in saves}, "G_max": max(rc["G"]), "G_last": rc["G"][-1],
            "kl_last": kl[-1], "updates": len(lines),
            "seconds_per_update": float(np.median(np.diff([d["time"] for d in lines]))) if len(lines) > 2 else None}


def select(cells, m: float) -> dict:
    """The plan's rule over candidate cells (dicts with lr, update, S_dev): the highest S_dev; cells within m tie with it;
    ties go to the lower LR, then the earlier save."""
    if not cells:
        raise ValueError("no candidate cell")
    best = max(cells, key=lambda c: c["S_dev"])
    tied = [c for c in cells if c["S_dev"] >= best["S_dev"] - m]
    chosen = min(tied, key=lambda c: (c["lr"], c["update"]))
    return {"best": best, "tied": tied, "selected": chosen}


def select_pool(cells, m: float) -> dict:
    """The beta = 0.2 pool (the plan's KL guard, settled 2026-12-04 13:00): the selected beta = 0.05 cell and the beta = 0.2
    run's candidate saves under the selection rule. The highest S_dev; cells within m tie with it; ties go to the earlier
    save, then to beta = 0.2 (the policy that moved less)."""
    if not cells:
        raise ValueError("no candidate cell")
    best = max(cells, key=lambda c: c["S_dev"])
    tied = [c for c in cells if c["S_dev"] >= best["S_dev"] - m]
    chosen = min(tied, key=lambda c: (c["update"], -c["beta"]))
    return {"best": best, "tied": tied, "selected": chosen}


def r2_decision(runs, nf: dict) -> dict:
    """R2's selection, go/no-go and its follow-ups, from read_run's runs, in the plan's order: the selection over the
    beta = 0.05 runs (the grid, and the edge LR once read); the edge run first when the selection sits at a grid edge
    and the LR beyond is not read; then, when the selected cell's run tripped the KL guard, the one beta = 0.2 run at the
    LR the selection sits at, and once read, its pool with the selected cell (`select_pool`). Nothing beyond it, even if
    it trips too. A run made out of that order is refused."""
    by = {(r["lr"], r["beta"]): r for r in runs}
    if len(by) != len(runs):
        raise ValueError("two runs at one (LR, beta)")
    missing = [lr for lr in GRID if (lr, 0.05) not in by]
    if missing:
        raise ValueError(f"the grid is incomplete: no run at LR {missing}")
    betas = [r for r in runs if r["beta"] == 0.2]
    if len(betas) > 1:
        raise ValueError(f"{len(betas)} beta = 0.2 runs: the plan allows one")
    m = nf["m"]
    main = [c for r in runs if r["beta"] == 0.05 for c in r["cells"]]
    sel = select(main, m)
    chosen = sel["selected"]
    out = {"m": m, "d0": nf["d0"], "start_S_dev": nf["start_S_dev"], "go_bar": nf["start_S_dev"] + m,
           "n_cells": len(main), "best": sel["best"], "tied": sel["tied"], "selected_beta005": chosen,
           "selected": chosen, "follow_up": []}
    edge = EDGE.get(chosen["lr"])
    run = by[(chosen["lr"], 0.05)]
    if edge is not None and (edge, 0.05) not in by:
        if betas:
            raise ValueError("a beta = 0.2 run before the edge run: the edge run comes first")
        out["follow_up"].append(f"edge run at LR {edge:g} (the selection sits at {chosen['lr']:g}), then read again"
                                + ("; its run tripped the KL guard, so the beta = 0.2 run comes after, at the LR the "
                                   "selection then sits at" if run["trip"] is not None else ""))
    elif betas and (betas[0]["lr"] != chosen["lr"] or run["trip"] is None):
        raise ValueError(f"a beta = 0.2 run at LR {betas[0]['lr']:g}, but the selection sits at {chosen['lr']:g}, whose "
                         f"run {'tripped' if run['trip'] is not None else 'did not trip'}")
    elif run["trip"] is not None and not betas:
        out["follow_up"].append(f"beta = 0.2 rerun at LR {chosen['lr']:g} (its run stopped at the KL guard, update "
                                f"{run['trip']})")
    elif betas:
        ps = select_pool([chosen] + betas[0]["cells"], m)
        out["beta02_pool"] = {"best": ps["best"], "tied": ps["tied"], "n_beta02_cells": len(betas[0]["cells"]),
                              "beta02_trip": betas[0]["trip"]}
        out["selected"] = ps["selected"]
    out["edge_selection"] = out["selected"]["lr"] in EDGE.values()
    out["go"] = (not out["follow_up"]) and out["selected"]["S_dev"] >= nf["start_S_dev"] + m
    out["verdict"] = ("pending: " + "; ".join(out["follow_up"])) if out["follow_up"] else ("GO" if out["go"] else "NO-GO")
    return out


def plot_runs(runs, stamp_dirs, out: Path) -> None:
    """R2's KL curves: per run, G_t (the guard's statistic) and the per-update KL over the updates, the saves marked and
    the guard's 1.0 drawn; beside, the reward at the moving counts (a 10-update mean)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for r in sorted(runs, key=lambda r: (r["beta"], r["lr"])):
        lines = [json.loads(x) for x in (Path(r["stamp_dir"]) / "runs" / r["label"] / "rl_updates.jsonl").read_text().splitlines()
                 if x.strip()]
        u = np.array([d["update"] for d in lines])
        g = np.array([d["kl_guard_stat"] for d in lines])
        kl = np.array([d["kl"] for d in lines])
        rw = np.array([d["reward"] for d in lines])
        name = f"LR {r['lr']:g}" + (f", beta {r['beta']:g}" if r["beta"] != 0.05 else "")
        (h,) = ax.plot(u, g, lw=1.8, label=name)
        ax.plot(u, kl, lw=0.6, alpha=0.35, color=h.get_color())
        sv = [c["update"] for c in r["cells"]]
        ax.plot(sv, [g[x - 1] for x in sv], "o", ms=4, color=h.get_color())
        if r["trip"]:
            ax.axvline(r["trip"], color=h.get_color(), ls=":", lw=1)
        sm = np.convolve(rw, np.ones(10) / 10, mode="valid")
        bx.plot(u[9:], sm, lw=1.5, color=h.get_color(), label=name)
    ax.axhline(R2_GUARD, color="0.3", ls="--", lw=1)
    ax.set(xlabel="update", ylabel="KL to the start per sample (nats)", title="G_t (10-update mean, bold) and per update")
    bx.set(xlabel="update", ylabel="reward at the moving counts", title="reward (10-update mean)")
    ax.legend(frameon=False)
    bx.legend(frameon=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def run_labels(stamp_dir: Path) -> list:
    """The RL runs of a stamp dir: the labels under runs/ (kit/jobs/r2_grid*.sh's copies of each run's records,
    runs/<label>/). kit/pull_r2.sh also puts each run's own directory there, less its weights (runs/r2_<label>_s42_<stamp>/);
    each such directory must belong to a label of this stamp. Any other name is refused."""
    sd = Path(stamp_dir)
    names = sorted(p.name for p in (sd / "runs").iterdir())
    labels = []
    for n in names:
        try:
            parse_label(n)
            labels.append(n)
        except ValueError:
            pass
    for n in names:
        if n in labels:
            continue
        parts = n.split("_s42_")
        if not (len(parts) == 2 and parts[0].startswith("r2_") and parts[0][3:] in labels and parts[1] == sd.name):
            raise ValueError(f"{sd / 'runs' / n}: neither a run's records (lr<LR>[b02]) nor a pulled run of this stamp")
    if not labels:
        raise ValueError(f"{sd / 'runs'}: no run")
    return labels


def cmd_r2read(a) -> int:
    nf = noise_floor(Path(a.noise), Path(a.rows))
    runs = []
    for sd in a.stamp_dirs:
        sd = Path(sd)
        for label in run_labels(sd):
            runs.append(read_run(sd, label, Path(a.rows)))
    dec = r2_decision(runs, nf)
    print(f"noise floor: start S_dev {nf['start_S_dev']:.4f} (seed 1: {nf['start_S_dev_seed1']:.4f}), d0 {nf['d0']:.4f}, "
          f"m {nf['m']:.4f}; go bar {dec['go_bar']:.4f}")
    print(f"{'run':>12} {'LR':>7} {'beta':>5} {'save':>5} {'S2':>8} {'S1+S2':>8} {'S_dev':>8} {'G_t':>7}")
    tied = dec["tied"] + (dec["beta02_pool"]["tied"] if "beta02_pool" in dec else [])
    for r in sorted(runs, key=lambda r: (r["beta"], r["lr"])):
        for c in r["cells"]:
            flag = " <- selected" if c is dec["selected"] else (" (tied)" if any(c is t for t in tied) else "")
            print(f"{r['label']:>12} {r['lr']:7.0e} {r['beta']:5.2f} {c['update']:5d} {c['S2']:8.4f} {c['S1S2']:8.4f} "
                  f"{c['S_dev']:8.4f} {c['G']:7.4f}{flag}")
        print(f"{'':>12} KL guard: {'trip at ' + str(r['trip']) if r['trip'] else 'no trip'}; G max {r['G_max']:.4f}, "
              f"last {r['G_last']:.4f}; {r['updates']} updates, {r['seconds_per_update'] or float('nan'):.2f} s each")
    s = dec["selected"]
    print(f"selected: {s['label']} save {s['update']} S_dev {s['S_dev']:.4f} (best {dec['best']['label']} save "
          f"{dec['best']['update']} {dec['best']['S_dev']:.4f}; {len(dec['tied'])} cell(s) tied within m)"
          f"{'; an edge selection' if dec['edge_selection'] else ''}")
    if "beta02_pool" in dec:
        bp = dec["beta02_pool"]
        print(f"beta = 0.2 pool: the beta = 0.05 cell {dec['selected_beta005']['label']} save "
              f"{dec['selected_beta005']['update']} and {bp['n_beta02_cells']} beta = 0.2 save(s) (its run "
              f"{'tripped at ' + str(bp['beta02_trip']) if bp['beta02_trip'] else 'did not trip'}): {len(bp['tied'])} tied")
    print(f"verdict: {dec['verdict']}")
    if a.plot:
        plot_runs(runs, a.stamp_dirs, Path(a.plot))
        print(f"KL curves: {a.plot}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"noise_floor": nf, "runs": runs, "decision": dec,
                                            "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1, default=str) + "\n")
    return 0


def find_val(val_root: Path, label: str, k: int) -> Path:
    """kit/jobs/r2_val.sh's decode of unit `label` at K = k: exactly one <val>/k<K>/<label>/<checkpoint>/(val|k64)."""
    hits = sorted((Path(val_root) / f"k{k}" / label).glob("checkpoint-*/" + ("k64" if k == 64 else "val")))
    if len(hits) != 1:
        raise ValueError(f"{val_root}/k{k}/{label}: {len(hits)} decodes, not one")
    return hits[0]


def cmd_r2val(a) -> int:
    sel = json.loads(Path(a.r2read).read_text())["decision"]
    if sel["verdict"] != "GO":
        raise SystemExit(f"{a.r2read}: the train-dev verdict is {sel['verdict']}, not GO: val is not read")
    s = sel["selected"]
    reads = {u: {k: val_read(find_val(a.val, u, k), k) for k in VAL_K[u]} for u in VAL_UNITS}
    upd = f"checkpoint-{s['update']}"
    for u in ("rl", "ctlA", "ctlB"):
        for k, r in reads[u].items():
            if Path(r["save"]).name != upd:
                raise ValueError(f"{u} at K = {k} decoded {r['save']}, not the selected update's {upd}")
    for k, r in reads["rl"].items():
        if r["save_weights_sha256"] != s["save_weights_sha256"]:
            raise ValueError(f"RL at K = {k}: weights {r['save_weights_sha256']}, not the selected cell's "
                             f"{s['save_weights_sha256']}")
    for k, r in reads["start"].items():
        if r["save_weights_sha256"] != R2_START_SHA:
            raise ValueError(f"the start at K = {k}: weights {r['save_weights_sha256']}, not {R2_START_SHA}")
    o4b = o4b_val()
    tab = {u: {k: {c: reads[u][k][c] for c in CONDS} for k in VAL_K[u]} for u in VAL_UNITS}
    rule = r2_val_rule(tab["rl"], tab["ctlA"], tab["ctlB"], o4b)
    print(f"R2's val read (the 16th trial): the selected cell {s['label']} save {s['update']} (S_dev {s['S_dev']:.4f})")
    print(f"{'':>10} {'K':>3} {'S2':>8} {'S1+S2':>8}")
    for u in VAL_UNITS:
        for k in VAL_K[u]:
            print(f"{u:>10} {k:3d} {tab[u][k]['S2']:8.4f} {tab[u][k]['S1S2']:8.4f}")
    for k in (8, 64):
        print(f"{'O4b (O7)':>10} {k:3d} {o4b[k]['S2']:8.4f} {o4b[k]['S1S2']:8.4f}")
    for k in (8, 64):
        b = rule["by_k"][k]
        print(f"K = {k}: on the less favourable row RL - O4b {b['rl_minus_o4b']:+.4f} (>= 1.0: {b['condition_1']}), "
              f"RL - A {b['rl_minus_A']:+.4f}, RL - B {b['rl_minus_B']:+.4f} (both >= 0.5: {b['condition_2']})")
    print(f"verdict: ({rule['verdict']})" + (f" at K = {rule['passing_k']}" if rule["passing_k"] else ""))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"selected": s, "reads": reads, "o4b": o4b, "rule": rule,
                                            "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1, default=str) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("decode")
    s.add_argument("--save", required=True, help="a checkpoint of an RL run, or its start save")
    s.add_argument("--out", type=Path, required=True, help="path without suffix: <out>.npz and <out>.json")
    s.add_argument("--rows", default=None, help="a row file (sorted, unique index rows), served in the train role")
    s.add_argument("--role", default=None, choices=("train_dev", "val"))
    s.add_argument("--conditions", default="S2,S1S2")
    s.add_argument("--config", default="eo_ben/benv2_rl")
    s.add_argument("--init-from", default=BASE)
    s.add_argument("--k", type=int, default=8)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--batch", type=int, default=64)
    s.add_argument("--autocast", choices=("none", "bf16"), default="none")
    s.add_argument("--limit", type=int, default=None, help="tests only: a sorted random subset of the inputs")
    s.add_argument("--allow-titan-v", action="store_true", help="only under a power watchdog (CLAUDE.md)")
    s.add_argument("--override", action="append", default=[], help="more Hydra overrides (e.g. ben.root=... on RCP)")
    s = sub.add_parser("score")
    s.add_argument("npz", nargs="+")
    s = sub.add_parser("sdev", help="O7's read of train-dev decodes (eval_ben.py's .../<checkpoint>/train_dev/)")
    s.add_argument("dirs", nargs="+")
    s.add_argument("--rows", default=str(TRAIN_DEV))
    s.add_argument("--json", default=None)
    s = sub.add_parser("r2read", help="R2's selection and go/no-go on train-dev (kit/jobs/r2_grid.sh's stamp dirs)")
    s.add_argument("stamp_dirs", nargs="+", help="/data/enric/reports/paper_c/rl/r2/<stamp> (runs/ and tdev/)")
    s.add_argument("--noise", required=True, help="the noise floor's tdev dir (start_s0/, start_s1/)")
    s.add_argument("--rows", default=str(TRAIN_DEV))
    s.add_argument("--json", default=None)
    s.add_argument("--plot", default=None, help="a PNG of the runs' KL curves and rewards")
    s = sub.add_parser("r2val", help="R2's val read and its rule (kit/jobs/r2_val.sh's decodes), only after the go")
    s.add_argument("val", type=Path, help="/data/enric/reports/paper_c/rl/r2/<stamp>/val (k1/, k8/, k64/)")
    s.add_argument("--r2read", required=True, help="r2read's --json: the selected cell, and a GO")
    s.add_argument("--json", default=None)
    a = ap.parse_args()
    return {"decode": cmd_decode, "score": cmd_score, "sdev": cmd_sdev, "r2read": cmd_r2read, "r2val": cmd_r2val}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
