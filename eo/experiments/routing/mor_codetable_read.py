#!/usr/bin/env python
"""mor-codetable's read (CPU, .venv): the code-table arm CT, read by the rule of its design note
(/data/enric/reports/paper_c/mor_router_inputs/notes/mor-codetable.md §5, §6, §12, §13, §14 and §15), applied as
written. The rule was written 2026-12-21 22:58 to 2026-12-22 00:22 CET, before any CT run.

CT_k is R_k's recipe (the random router on the MoR task mixture, 3,300 updates, fp16), except that every image code's
depth is fixed once, at random, at A_k's load (eo/train/code_tables/ct_s<k>.json, mor.token.depth_table in code mode,
gate `draw`).

    python eo/experiments/routing/mor_codetable_read.py selftest [--out DIR]
    python eo/experiments/routing/mor_codetable_read.py treecheck --e1 E1_ROOT [--out DIR]   (GR4: E1_ROOT/e1_A42)
    python eo/experiments/routing/mor_codetable_read.py read --runs '{"CT42": RUN_DIR, "CT43": RUN_DIR}' \
        --weights '{"CT42": W_DIR, "CT43": W_DIR}' --e1 E1_ROOT --out DIR

Inputs of `read`:
  --runs     the pulled reading files (pull_ct.sh): depth_shares.jsonl, SHA256SUMS, train_done.json, temporal_data.json,
             checkpoint-*/{trainer_state.json, depth_table.json}, joblogs/mxct-<run>.sentinel.log;
  --weights  the pulled weights (/data/enric/runs/pretrain/phase3/<run>): checkpoint-3300's files and SHA256SUMS;
  --e1       E1 at 3300 (eval_checkpoint.py's per-token arrays, fp32, GTX Titan X) as <E1_ROOT>/e1_<TAG>/checkpoint-3300,
             with treecheck.json (GR4) in E1_ROOT; the comparators' are the stored arrays of E1_STORE.
Writes read.json and read.md. Exit 1 if a gate of the read fails (nothing is read past it).

The third seed (note §22, 2026-12-22 11:47 CET, and §22.6, 12:13 CET, written before any seed-44 E1 number): A44 is
A-mx at seed 44, CT44 is ct_s44 (drawn at A44's E1 load) over R-mx at seed 44, both trained as A42/A43 and CT42/CT43.

    python eo/experiments/routing/mor_codetable_read.py selftest3 [--out DIR]
    python eo/experiments/routing/mor_codetable_read.py read3 --runs '{"CT42": .., "CT43": .., "CT44": .., "A44": ..}' \
        --weights '{same keys}' --e1 E1_ROOT --out DIR     (E1_ROOT holds e1_CT42, e1_CT43, e1_CT44, e1_A44, treecheck.json)

read3 writes read3.json and read3.md; eo/train/code_tables/ct_s44.json must be in the fork and equal MANIFEST_ct44.txt's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))

import paper_b_criteria as PB  # noqa: E402
from eo.routing import mx_classes as MX  # noqa: E402
from eo.routing import stats as ST  # noqa: E402

SLOTS = list(MX.SLOTS)
IMG = ("S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC")
MODS = {1: "S2L2A", 2: "S1GRD", 3: "S1RTC", 4: "DEM", 5: "NDVI", 6: "LULC"}
C1_RHO, C1_BAND, C2_BAND = 0.9, 0.3, 0.3
SEEDS = (42, 43)
LOAD_BAND = 0.10                 # §5: the late window's slot shares against the table's train-split load
EQ_COMPUTE = 0.10                # §6: the equal-compute flag, passes of mean depth per modality
SLOT_CHECK = ("S2L2A", "DEM", "NDVI", "LULC")
#: §15, the manifest route: the manifest CT trained from (/data/enric/rcp_mormx/mor_ct/MANIFEST_ct.txt)
MANIFEST_SHA = "3a6c77ecb51331eeaf029181c0fcafb38371bfcf4bd2ecb60b5d4161f3f28563"
TABLE = {42: ("eo/train/code_tables/ct_s42.json", "f59f618838a5377be746522f2da3540f17609abcc05f571ed70a6f3188f83b1f"),
         43: ("eo/train/code_tables/ct_s43.json", "e304e061c50cfdf343533c9c6d89f640bee13bed3919307ddfe3aa2cd1928099")}

W, P3 = Path("/data/enric/runs/mor_ma1_weights"), Path("/data/enric/runs/pretrain/phase3")
COMP_RUNS = {"A42": W / "mxa_m1_s42_20261208_0325", "A43": W / "mxa_m2_s43_20261208_1608",
             "R42": P3 / "mxr_m1_s42_20261208_1133", "R43": P3 / "mxr_m2_s43_20261208_2049",
             "V5": P3 / "mxv5_m2_s42_20261208_2210",
             "V842": P3 / "mxv8_m3_s42_20261215_1922", "V843": P3 / "mxv8_m3_s43_20261216_0304",
             "U242": P3 / "mxu2_m2_s42_20261208_1613", "U243": P3 / "mxu2_m3_s43_20261215_2232"}
R1, M3 = Path("/data/enric/reports/mor_mix/read1/e1_fp32"), Path("/data/enric/reports/mor_mix/m3/e1_fp32")
HXE = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/mor-warmup/hx/e1_fp32")
E1_STORE = {"A42": R1 / "e1_A42", "A43": R1 / "e1_A43", "R42": R1 / "e1_R42", "R43": R1 / "e1_R43", "V5": R1 / "e1_V5",
            "U242": R1 / "e1_U2", "V842": M3 / "e1_V8_42", "V843": M3 / "e1_V8_43", "U243": M3 / "e1_U2_43"}
E1_BESIDE = {"HX990_42": HXE / "e1_HX990_42", "HX990_43": HXE / "e1_HX990_43"}
# the stored mixture runs' depth shares (GR5, GR6) and Read-1's C1/C2 (c12.json)
DS_RUNS = {"A42": Path("/data/enric/reports/mor_mix/m1/runs/mxa_m1_s42_20261208_0325"),
           "R42": Path("/data/enric/reports/mor_mix/m1/runs/mxr_m1_s42_20261208_1133"),
           "A43": Path("/data/enric/reports/mor_mix/m2/runs/mxa_m2_s43_20261208_1608"),
           "R43": Path("/data/enric/reports/mor_mix/m2/runs/mxr_m2_s43_20261208_2049")}
C12 = Path("/data/enric/reports/mor_mix/read1/c12.json")
WU_READ = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/mor-warmup/read/read.json")
E1_SUMMARY = {"read1": Path("/data/enric/reports/mor_mix/read1/e1_fp32/summary.json"),
              "m3": Path("/data/enric/reports/mor_mix/m3/e1_summary.json")}
MAPS = ("pastis", "cloudsen12", "kurosiwo")
R1_TOL = 2e-3                    # Read-1's per-modality CE tolerance for fp16-stored arrays (read1_e1_summary.py)


def windows() -> dict:
    """§6.1.1's windows from step 0 (no switch), as §13 reads them."""
    return {"plateau": (990, 2970), "late": (1980, 3300), "anneal": (2971, 3300), "c2_first": (1981, 2640)}


# ------------------------------------------------------------------------------------------------ the training table
def table(run_dir: Path) -> dict:
    """Per update, each primary slot's mean depth from the top-1 counts (read_m2.slot_table's measure, through
    paper_b_criteria's mixture loader), and its depth shares."""
    streams, classes, steps, counts, _ = PB.load_mx_run(run_dir)
    sc, _ = PB.mx_slot_counts(streams, classes, counts)
    d = np.arange(1, sc.shape[2] + 1)
    n = sc.sum(2)
    with np.errstate(invalid="ignore", divide="ignore"):
        md = (sc * d).sum(2) / n
        sh = sc / n[:, :, None]
    return {"steps": steps, "md": md, "n": n, "sh": sh, "sc": sc}


def win_table(t: dict, a: int, b: int) -> dict:
    sel = (t["steps"] >= a) & (t["steps"] <= b)
    out = {}
    for k, m in enumerate(SLOTS):
        ok = sel & (t["n"][:, k] > 0)
        out[m] = float(t["md"][ok, k].mean()) if ok.any() else None
    return out


def win_shares(t: dict, a: int, b: int) -> dict:
    """{slot: time-mean depth shares (d1, d2, d3)} over updates a..b, and the per-update extremes against a reference."""
    sel = (t["steps"] >= a) & (t["steps"] <= b)
    out = {}
    for k, m in enumerate(SLOTS):
        ok = sel & (t["n"][:, k] > 0)
        out[m] = t["sh"][ok, k].mean(0).tolist() if ok.any() else None
    return out


def per_update(t: dict, k: int, a: int, b: int) -> np.ndarray:
    sel = (t["steps"] >= a) & (t["steps"] <= b) & (t["n"][:, k] > 0)
    return t["md"][sel, k]


def c1_pair(ta: dict, tb: dict) -> dict:
    """rho >= 0.9 and every |d| <= 0.3 over the nine slots; exact permutation p and mean |d| beside."""
    if any(ta[m] is None or tb[m] is None for m in SLOTS):
        return {"passes": False, "why": "a slot with no positions in the window"}
    a = [ta[m] for m in SLOTS]
    b = [tb[m] for m in SLOTS]
    dl = np.subtract(a, b)
    rho = float(ST.spearman(a, b))
    mx = float(np.max(np.abs(dl)))
    return {"rho": rho, "p_exact": float(ST.exact_p(a, b)), "max_abs": mx, "mean_abs": float(np.abs(dl).mean()),
            "argmax": SLOTS[int(np.argmax(np.abs(dl)))], "delta": dict(zip(SLOTS, map(float, dl))),
            "a": dict(zip(SLOTS, a)), "b": dict(zip(SLOTS, b)),
            "passes": bool(rho >= C1_RHO - 1e-12 and mx <= C1_BAND + 1e-12)}


def c1(ta_run: dict, tb_run: dict) -> dict:
    w = windows()
    out = {k: c1_pair(win_table(ta_run, *w[k]), win_table(tb_run, *w[k])) for k in ("plateau", "late")}
    out["passes"] = bool(out["plateau"].get("passes") and out["late"].get("passes"))
    return out


def c2_run(t: dict, first=None, anneal=None) -> dict:
    w = windows()
    first, anneal = first or w["c2_first"], anneal or w["anneal"]
    out = {m: PB._c2_interval(per_update(t, k, *first), per_update(t, k, *anneal)) for k, m in enumerate(SLOTS)}
    st = [out[m]["state"] for m in SLOTS]
    return {"slots": out, "stable": all(x == "stable" for x in st),
            "verdict": "stable" if all(x == "stable" for x in st) else "unstable" if "unstable" in st else "undetermined"}


def c2_point(t: dict, first, anneal) -> dict:
    """Read-1's C2 form (read1_c12.c2): each slot's anneal window mean minus the first window's."""
    a, b = win_table(t, *anneal), win_table(t, *first)
    return {m: a[m] - b[m] for m in SLOTS}


# ------------------------------------------------------------------------------------------------ E1 and map3
def e1_load(d: Path) -> dict:
    d = Path(d) / "checkpoint-3300"
    z = np.load(d / "tokens_router.npz")
    m = json.loads((d / "metrics.json").read_text())
    lm = z["label_mod"].astype(np.int64)
    ce = z["ce"].astype(np.float64)
    img = lm > 0
    return {"s": (ce * img).sum(1), "n": img.sum(1), "rows": np.load(d / "eval_rows.npy"), "precision": m.get("precision"),
            "gpu": m.get("gpu"), "e1": float((ce * img).sum() / img.sum()), "lm": lm, "ce": ce,
            "im": z["input_mod"].astype(np.int64) if "input_mod" in z.files else None,
            "depth": z["depth"].astype(np.int64) if "depth" in z.files else None,              # a vanilla has none
            "label": z["label"].astype(np.int64) if "label" in z.files else None, "metrics": m, "dir": str(d)}


def e1_paired(x: dict, y: dict, seed=0) -> dict:
    assert np.array_equal(x["rows"], y["rows"]) and np.array_equal(x["n"], y["n"]), "E1: not the same rows"
    d = x["s"] - y["s"]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (2000, len(d)))
    bs = d[idx].sum(1) / x["n"][idx].sum(1)
    return {"diff": float(d.sum() / x["n"].sum()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]}


def per_mod(e: dict) -> dict:
    return {MODS[k]: float(e["ce"][e["lm"] == k].mean()) for k in MODS if (e["lm"] == k).any()}


def logged(run_dir: Path, c: int) -> dict | None:
    """The logged eval losses at step c, all saves' trainer states searched (latest first)."""
    for st in sorted(Path(run_dir).glob("checkpoint-*/trainer_state.json"), key=lambda p: -int(p.parent.name.split("-")[1])):
        out = {}
        for e in json.loads(st.read_text())["log_history"]:
            if e.get("step") == c:
                out.update({k[5:-5]: v for k, v in e.items() if k.startswith("eval_") and k.endswith("_loss")})
        if out:
            return out
    return None


def map3(lg: dict) -> float:
    return float(np.mean([lg[t] for t in MAPS]))


# ------------------------------------------------------------------------------------------------ the read's gates
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rec_table(r: dict) -> dict:
    """A checkpoint's depth_table.json, as depth_table.write_record writes it: {"version": 1, "table": {"mode",
    "sha256", "gate", "frame"}, "global_step", "origin", "codes"}. The table's identity is the nested "table"
    (erratum, note §19: the first read looked for these keys at the top level). A record without it names no table."""
    t = r.get("table")
    return t if isinstance(t, dict) else {}


def names_table(r: dict, seed: int) -> bool:
    """§6's GR0 and §5's count check: the record names ct_s<seed>'s sha256, in the code mode, with R's gate."""
    t = rec_table(r)
    return t.get("mode") == "code" and t.get("sha256") == TABLE[seed][1] and t.get("gate") == "draw"


def gr0(run_dir: Path, w_dir: Path, seed: int, manifest_sha: str = MANIFEST_SHA) -> dict:
    """CT_k's checkpoint-3300 files match SHA256SUMS; every checkpoint's depth_table.json names ct_sk's sha256; the pod's
    manifest copy and train_done.json name the manifest it trained from (CT42/CT43's by default; CT44's, note §22)."""
    sums = {}
    for ln in (Path(w_dir) / "SHA256SUMS").read_text().splitlines():
        if ln.strip():
            h, f = ln.split(None, 1)
            sums[f.strip().lstrip("*")] = h
    listed = {f: h for f, h in sums.items() if f.startswith("./checkpoint-3300/")}
    bad = [f for f, h in listed.items() if not (Path(w_dir) / f).is_file() or sha256_file(Path(w_dir) / f) != h]
    here = sorted("./" + str(p.relative_to(w_dir)) for p in (Path(w_dir) / "checkpoint-3300").rglob("*") if p.is_file())
    unlisted = [f for f in here if f not in sums]
    recs, wrong = {}, []
    for p in sorted(Path(run_dir).glob("checkpoint-*/depth_table.json"), key=lambda q: int(q.parent.name.split("-")[1])):
        r = json.loads(p.read_text())
        t = rec_table(r)
        recs[p.parent.name] = {**{k: t.get(k) for k in ("mode", "sha256", "gate")}, "codes": r.get("codes")}
        if not names_table(r, seed):
            wrong.append(p.parent.name)
    cks = sorted(p.name for p in Path(run_dir).glob("checkpoint-*") if p.is_dir())
    missing = [c for c in cks if c not in recs]
    # §15 (the manifest route): the pod's copy of the manifest and train_done.json name the manifest that trained
    mc = Path(run_dir) / "joblogs" / f"mxct-{Path(run_dir).name}.manifest.txt"
    man_copy = mc.is_file() and sha256_file(mc) == manifest_sha
    td = Path(run_dir) / "train_done.json"
    man_done = td.is_file() and json.loads(td.read_text()).get("manifest_sha256") == manifest_sha
    ok = (bool(listed) and not bad and not unlisted and bool(recs) and not wrong and not missing and man_copy
          and man_done)
    return {"ok": ok, "files_listed": len(listed), "bad": bad, "unlisted": unlisted, "records": len(recs),
            "wrong_records": wrong, "checkpoints_without_record": missing, "record_3300": recs.get("checkpoint-3300"),
            "manifest_copy": bool(man_copy), "manifest_in_train_done": bool(man_done)}


def gr1(e: dict, ref: dict) -> dict:
    ok = bool(np.array_equal(e["rows"], ref["rows"]))
    ctl = not np.array_equal(np.roll(e["rows"], 1), ref["rows"])
    return {"ok": ok, "control_rolled_differs": bool(ctl)}


def gr2(e: dict, other_metrics: dict | None = None) -> dict:
    pm = per_mod(e)
    ref = e["metrics"]["modes"]["router"]["per_modality"]
    dif = max(abs(pm[n] - ref[n]["ce"]) for n in pm)
    out = {"ok": dif < R1_TOL, "diff": dif}
    if other_metrics is not None:                      # control: another run's metrics.json must not pass
        ref2 = other_metrics["modes"]["router"]["per_modality"]
        d2 = max(abs(pm[n] - ref2[n]["ce"]) for n in pm)
        out.update({"control_other_metrics_fails": bool(d2 >= R1_TOL), "control_diff": d2})
    return out


def image_input_positions(e: dict):
    """(row, t, input id) at the positions whose input is an image code predicting the next code of its block (input
    cells 0..194): input_mod[t] == label_mod[t] in 1..6; the input id is label[t - 1], whose modality must be the input's."""
    im, lm, lab = e["im"], e["lm"], e["label"]
    sel = (im >= 1) & (im <= 6) & (lm == im)
    sel[:, 0] = False
    r, t = np.nonzero(sel)
    ids = lab[r, t - 1]
    if not np.array_equal(lm[r, t - 1], im[r, t]):
        raise AssertionError("an image input's id (label[t - 1]) is not of the input's modality")
    return r, t, ids


def gr3(e: dict, id_depth: np.ndarray, control: dict | None = None) -> dict:
    """CT_k's E1 depth at every image-input position (cells 0..194) equals the table's depth for the input code."""
    r, t, ids = image_input_positions(e)
    want = id_depth[ids] + 1
    got = e["depth"][r, t]
    agree = float(np.mean(got == want))
    out = {"ok": bool(len(ids) > 0 and agree == 1.0), "positions": int(len(ids)), "agree": agree,
           "n_disagree": int((got != want).sum())}
    if control is not None:
        rc, tc, idc = image_input_positions(control)
        ac = float(np.mean(control["depth"][rc, tc] == id_depth[idc] + 1))
        out.update({"control_agree": ac, "control_below_half": bool(ac < 0.5)})
    return out


def gr4_compare(x: dict, ref: dict) -> dict:
    """GR4: the same rows, every per-token CE within 1e-6, every depth identical, the pooled CE equal at 6 decimals."""
    same_rows = bool(np.array_equal(x["rows"], ref["rows"]))
    shape = x["ce"].shape == ref["ce"].shape
    ce_max = float(np.max(np.abs(x["ce"] - ref["ce"]))) if shape else float("inf")
    dep = bool(shape and x["depth"] is not None and ref["depth"] is not None and np.array_equal(x["depth"], ref["depth"]))
    pooled = round(x["e1"], 6) == round(ref["e1"], 6)
    return {"ok": bool(same_rows and shape and ce_max <= 1e-6 and dep and pooled), "same_rows": same_rows,
            "ce_max_abs": ce_max, "depth_identical": dep, "pooled": [x["e1"], ref["e1"]], "pooled_equal_6dp": pooled}


# ------------------------------------------------------------------------------------------------ the verdicts
def gaps(meas: dict) -> dict:
    """gap_X(m) = |X43 - X42| for A, R, V8; V5's = the max of the three, per measure."""
    g = {}
    for m in ("E1", "map3"):
        g[m] = {X: abs(meas[f"{X}43"][m] - meas[f"{X}42"][m]) for X in ("A", "R", "V8")}
        g[m]["V5"] = max(g[m].values())
    return g


def compare(ct: dict, meas: dict, gp: dict, X: str, m: str) -> dict:
    """§6.1.1: gain iff CT_k - X_k < -gap for both seeds; behind iff > +gap for both; level otherwise. At 4 decimals,
    strict."""
    d = {k: ct[k][m] - (meas["V5"][m] if X == "V5" else meas[f"{X}{k}"][m]) for k in SEEDS}
    g = gp[m][X]
    gain = all(round(d[k] + g, 4) < 0 for k in SEEDS)
    behind = all(round(d[k] - g, 4) > 0 for k in SEEDS)
    return {"d": d, "gap": g, "state": "gain" if gain else "behind" if behind else "level",
            "seed_mean_d": float(np.mean(list(d.values())))}


def question(delta: dict, gap_a: float) -> dict:
    """§6's verdict on E1, delta_k = CT_k - A_k: reaches iff <= +gap_A on both seeds (gains over A iff < -gap_A on
    both); falls short iff > +gap_A on both; not settled otherwise. At 4 decimals; reaches uses <=."""
    reach = {k: round(delta[k] - gap_a, 4) <= 0 for k in SEEDS}
    short = {k: round(delta[k] - gap_a, 4) > 0 for k in SEEDS}
    gain = {k: round(delta[k] + gap_a, 4) < 0 for k in SEEDS}
    if all(reach.values()):
        v = "CT gains over A" if all(gain.values()) else "CT reaches A"
    elif all(short.values()):
        v = "CT falls short of A"
    else:
        v = "not settled"
    return {"verdict": v, "delta": delta, "gap_A": gap_a, "reaches": reach, "falls_short": short, "gains": gain}


def router_variant(c1v: dict, c2v: dict, cmp: dict) -> dict:
    """§13: §6.0's router-variant verdict in §6.1.1's form."""
    c1p = bool(c1v.get("passes"))
    c2p = all(c2v[k]["stable"] for k in SEEDS)
    A = {m: cmp["A"][m]["state"] for m in ("E1", "map3")}
    over_a = any(A[m] == "gain" and A[o] != "behind" for m, o in (("E1", "map3"), ("map3", "E1")))
    works = bool(c1p and c2p and over_a)
    claim = bool(works and any(cmp[X][m]["state"] == "gain" for X in ("R", "V5", "V8") for m in ("E1", "map3")))
    return {"C1_verdict": "pass on two seeds" if c1p else "fail", "C2_verdict": "pass" if c2p else "fail", "over_A": A,
            "gain_over_A_without_behind": over_a, "works": works, "carries_claim": claim}


# ------------------------------------------------------------------------------------------------ counting (§5)
def counts_ok(run_dir: Path, seed: int, t: dict, table_shares: dict) -> dict:
    rd = Path(run_dir)
    run = rd.name
    chk = {}
    sl = rd / "joblogs" / f"mxct-{run}.sentinel.log"
    chk["sentinel_never_stopped"] = (not (rd / "sentinel_stop.json").exists() and not (rd / "record_stop.json").exists()
                                     and sl.exists() and not any(" STOP" in ln for ln in sl.read_text().splitlines()))
    chk["done_and_sums"] = (rd / "train_done.json").exists() and (rd / "SHA256SUMS").exists()
    st = rd / "checkpoint-3300" / "trainer_state.json"
    lg, evals = [], {}
    if st.exists():
        h = json.loads(st.read_text())
        chk["global_step_3300"] = h.get("global_step") == 3300
        for e in h["log_history"]:
            lg += [v for k, v in e.items() if k in ("loss", "grad_norm") or (k.startswith("eval_") and k.endswith("_loss"))]
            ev = {k: v for k, v in e.items() if k.startswith("eval_") and k.endswith("_loss")}
            if ev:
                evals.setdefault(int(e["step"]), {}).update(ev)
    else:
        chk["global_step_3300"] = False
    chk["finite"] = bool(lg) and all(isinstance(v, (int, float)) and math.isfinite(v) for v in lg)
    ks = sorted(evals)
    same = [(a, b) for a, b in zip(ks, ks[1:]) if evals[a] == evals[b]]
    chk["no_identical_successive_evals"] = bool(len(ks) >= 2 and not same)
    recs = [json.loads(p.read_text()) for p in rd.glob("checkpoint-*/depth_table.json")]
    cks = [p for p in rd.glob("checkpoint-*") if p.is_dir()]
    chk["every_checkpoint_names_its_table"] = bool(cks) and len(recs) == len(cks) and all(
        names_table(r, seed) for r in recs)
    steps = t["steps"]
    chk["depth_shares_span"] = bool(len(steps) == 3300 and int(steps[0]) == 1 and int(steps[-1]) == 3300)
    late = win_shares(t, *windows()["late"])
    dev = {m: float(np.max(np.abs(np.subtract(late[m], table_shares[m])))) for m in SLOT_CHECK}
    chk["late_load_within_0.10"] = all(v <= LOAD_BAND for v in dev.values())
    # beside (§14): the per-update extremes
    sel = (steps >= 1980) & (steps <= 3300)
    ext = {}
    for m in SLOT_CHECK:
        k = SLOTS.index(m)
        ok = sel & (t["n"][:, k] > 0)
        dv = np.abs(t["sh"][ok, k] - np.asarray(table_shares[m])[None, :]).max(1)
        ext[m] = {"max": float(dv.max()), "n_beyond_0.10": int((dv > LOAD_BAND).sum()), "n_updates": int(ok.sum())}
    return {"checks": chk, "counts": all(chk.values()), "late_window_deviation": dev, "per_update_beside": ext,
            "identical_successive_evals": same}


def table_train_shares(seed: int) -> dict:
    """The table's realised train-split shares per modality (stored in the file), mapped to the checked slots."""
    doc = json.loads((REPO / TABLE[seed][0]).read_text())
    rs = doc["build"]["realised"]
    return {m: list(rs[m]) for m in SLOT_CHECK}


# ------------------------------------------------------------------------------------------------ descriptive
def own_shares(e: dict) -> dict:
    """Per modality, the depth shares and mean depth over its image-input positions (cells 0..194), T18's frame."""
    r, t, ids = image_input_positions(e)
    out = {}
    for k, m in MODS.items():
        s = e["im"][r, t] == k
        d = e["depth"][r, t][s]
        if d.size:
            sh = [float(np.mean(d == j)) for j in (1, 2, 3)]
            out[m] = {"shares": sh, "mean": float(np.dot(sh, (1, 2, 3))), "n": int(d.size)}
    return out


# ------------------------------------------------------------------------------------------------ read
def read(a) -> int:
    from eo.train import code_table as CT
    runs = {k: Path(v) for k, v in json.loads(a.runs).items()}
    wdirs = {k: Path(v) for k, v in json.loads(a.weights).items()}
    E = Path(a.e1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"rule": "mor-codetable.md §5, §6, §12-§15 (2026-12-21 22:58 to 2026-12-22 00:22 CET)", "read_at": time.strftime("%F %T %Z"),
           "runs": {k: str(v) for k, v in runs.items()}, "weights": {k: str(v) for k, v in wdirs.items()},
           "gates": {}, "counts": {}, "verdict": {}, "descriptive": {}}
    tags = [f"CT{k}" for k in SEEDS]
    if sorted(runs) != tags or sorted(wdirs) != tags:
        raise SystemExit(f"--runs and --weights must name exactly {tags}")
    # GR4 first: the scoring tree
    tc = E / "treecheck.json"
    g4 = json.loads(tc.read_text()) if tc.exists() else {"ok": False, "why": f"no {tc}"}
    res["gates"]["GR4"] = g4
    e1 = {X: e1_load(d) for X, d in E1_STORE.items()}
    for X, d in E1_BESIDE.items():
        if (d / "checkpoint-3300" / "metrics.json").exists():
            e1[X] = e1_load(d)
    tabs, T = {}, {}
    for k in SEEDS:
        tag = f"CT{k}"
        tabs[k] = CT.read(REPO / TABLE[k][0], sha256=TABLE[k][1], n=3)
        e1[tag] = e1_load(E / f"e1_{tag}")
        res["gates"][f"GR0_{tag}"] = gr0(runs[tag], wdirs[tag], k)
        res["gates"][f"GR1_{tag}"] = gr1(e1[tag], e1["A42"])
        res["gates"][f"GR2_{tag}"] = gr2(e1[tag], e1[f"R{k}"]["metrics"])
        res["gates"][f"GR3_{tag}"] = gr3(e1[tag], tabs[k]["id_depth"].numpy(), control=e1[f"R{k}"])
        res["gates"][f"E1_precision_{tag}"] = {"ok": e1[tag]["precision"] == "fp32" and "TITAN X" in str(e1[tag]["gpu"]),
                                               "precision": e1[tag]["precision"], "gpu": e1[tag]["gpu"]}
        T[k] = table(runs[tag])
        res["counts"][tag] = counts_ok(runs[tag], k, T[k], table_train_shares(k))
    sc = selfcheck_stored()
    res["gates"]["GR5_GR6_and_stored"] = sc
    gate_ok = all(v.get("ok", False) and all(v.get(c, True) for c in ("control_rolled_differs",
                                                                       "control_other_metrics_fails",
                                                                       "control_below_half"))
                  for k, v in res["gates"].items() if k != "GR5_GR6_and_stored") and sc["ok"]
    res["gates_pass"] = bool(gate_ok)
    if not gate_ok:
        (out / "read.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
        print("a gate of the read FAILED: nothing read past it;", out / "read.json")
        return 1
    # measures
    meas = {}
    for X, rd in COMP_RUNS.items():
        lg = logged(rd, 3300)
        meas[X] = {"E1": e1[X]["e1"], "map3": map3(lg) if lg else float("nan")}
    ct = {}
    for k in SEEDS:
        lg = logged(runs[f"CT{k}"], 3300)
        ct[k] = {"E1": e1[f"CT{k}"]["e1"], "map3": map3(lg) if lg else float("nan")}
    gp = gaps(meas)
    res["measures"] = {"comparators": meas, "CT": {f"CT{k}": ct[k] for k in SEEDS}, "gaps": gp,
                       "CT_gap": {m: abs(ct[43][m] - ct[42][m]) for m in ("E1", "map3")}}
    # the question (§6), paired by row
    pair = {k: e1_paired(e1[f"CT{k}"], e1[f"A{k}"]) for k in SEEDS}
    delta = {k: pair[k]["diff"] for k in SEEDS}
    res["verdict"]["question"] = question(delta, gp["E1"]["A"])
    res["verdict"]["question"]["paired_ci95"] = {k: pair[k]["ci95"] for k in SEEDS}
    # §6.1.1's comparisons
    cmp = {X: {m: compare(ct, meas, gp, X, m) for m in ("E1", "map3")} for X in ("A", "R", "V5", "V8")}
    res["verdict"]["comparisons"] = cmp
    # §13: C1, C2, §6.0's router-variant verdict
    c1v = c1(T[42], T[43])
    c2v = {k: c2_run(T[k]) for k in SEEDS}
    res["verdict"]["C1"] = c1v
    res["verdict"]["C2"] = c2v
    res["verdict"]["router_variant"] = router_variant(c1v, c2v, cmp)
    res["verdict"]["all_runs_count"] = all(res["counts"][f"CT{k}"]["counts"] for k in SEEDS)
    # descriptive
    D = res["descriptive"]
    D["paired_e1"] = {f"CT{k} - {X}{k}": e1_paired(e1[f"CT{k}"], e1[f"{X}{k}"]) for k in SEEDS for X in ("A", "R", "V8")}
    D["paired_e1"].update({f"CT{k} - V5": e1_paired(e1[f"CT{k}"], e1["V5"]) for k in SEEDS})
    phi = {}
    for k in SEEDS:
        rc = e1_paired(e1[f"R{k}"], e1[f"CT{k}"])["diff"]
        ra = e1_paired(e1[f"R{k}"], e1[f"A{k}"])["diff"]
        phi[k] = {"R_minus_CT": rc, "R_minus_A": ra, "phi": rc / ra if ra else float("nan")}
    D["phi"] = phi
    D["per_modality_e1"] = {X: per_mod(e1[X]) for X in (f"CT{k}" for k in SEEDS)}
    D["per_modality_e1"].update({X: per_mod(e1[X]) for X in ("A42", "A43", "R42", "R43")})
    eqc = {}
    for k in SEEDS:
        oc, oa = own_shares(e1[f"CT{k}"]), own_shares(e1[f"A{k}"])
        diff = {m: oc[m]["mean"] - oa[m]["mean"] for m in oc if m in oa}
        eqc[f"CT{k}"] = {"CT": oc, "A": oa, "mean_depth_diff": diff,
                         "flag": any(abs(v) > EQ_COMPUTE for v in diff.values()),
                         "body_mean_depth": {"CT": e1[f"CT{k}"]["metrics"]["modes"]["router"].get("mean_depth_body"),
                                             "A": e1[f"A{k}"]["metrics"]["modes"]["router"].get("mean_depth_body")}}
    D["equal_compute"] = eqc
    D["training_load"] = {f"CT{k}": {w: win_shares(T[k], *windows()[w]) for w in ("plateau", "late", "anneal")}
                          for k in SEEDS}
    D["training_table"] = {f"CT{k}": {w: win_table(T[k], *windows()[w]) for w in ("plateau", "late", "anneal")}
                           for k in SEEDS}
    D["beside"] = {X: {"E1": e1[X]["e1"]} for X in ("U242", "U243", "HX990_42", "HX990_43") if X in e1}
    for X in ("U242", "U243"):
        lg = logged(COMP_RUNS[X], 3300)
        if lg:
            D["beside"][X]["map3"] = map3(lg)
    (out / "read.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (out / "read.md").write_text(report(res) + "\n")
    print(report(res))
    return 0


def report(res: dict) -> str:
    v = res["verdict"]
    q = v["question"]
    L = [f"# mor-codetable: the read ({res['read_at']})", "", f"Rule: {res['rule']}. Gates of the read: "
         f"{'all pass' if res['gates_pass'] else 'FAIL'}. Runs count (§5): "
         + ", ".join(f"{t} {'yes' if c['counts'] else 'NO'}" for t, c in res["counts"].items()), "",
         f"## The question (§6): {q['verdict']}", "",
         "| seed | Δ = CT − A (E1) | 95% CI | gap_A | reaches | falls short | gains |", "|---|---|---|---|---|---|---|"]
    for k in SEEDS:
        ci = q["paired_ci95"][k]
        L.append(f"| {k} | {q['delta'][k]:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] | {q['gap_A']:.4f} | {q['reaches'][k]} | "
                 f"{q['falls_short'][k]} | {q['gains'][k]} |")
    L += ["", "## §6.1.1's comparisons (gain / level / behind; both seeds beyond gap_X)", "",
          "| X | E1: d42, d43 (gap) | E1 | map3: d42, d43 (gap) | map3 |", "|---|---|---|---|---|"]
    for X, c in v["comparisons"].items():
        e, m = c["E1"], c["map3"]
        L.append(f"| {X} | {e['d'][42]:+.4f}, {e['d'][43]:+.4f} ({e['gap']:.4f}) | {e['state']} | "
                 f"{m['d'][42]:+.4f}, {m['d'][43]:+.4f} ({m['gap']:.4f}) | {m['state']} |")
    c1v, rv = v["C1"], v["router_variant"]
    L += ["", f"## §13: C1 {rv['C1_verdict']}, C2 {rv['C2_verdict']}; §6.0's router variant: works {rv['works']}, "
          f"carries the claim {rv['carries_claim']}", ""]
    for w in ("plateau", "late"):
        x = c1v[w]
        if "rho" in x:
            L.append(f"- C1 {w}: ρ {x['rho']:.3f} (exact p {x['p_exact']:.4f}), max |Δ| {x['max_abs']:.3f} ({x['argmax']}), "
                     f"mean |Δ| {x['mean_abs']:.3f}: {'pass' if x['passes'] else 'fail'}")
    for k in SEEDS:
        s = v["C2"][k]["slots"]
        L.append(f"- C2 CT{k}: {v['C2'][k]['verdict']}; " + ", ".join(
            f"{m} {s[m].get('diff', float('nan')):+.3f}" for m in SLOTS))
    D = res["descriptive"]
    L += ["", "## Descriptive", "",
          "- φ (share of A's edge over R that CT reproduces): " + ", ".join(
              f"seed {k} {D['phi'][k]['phi']:.2f} (R−CT {D['phi'][k]['R_minus_CT']:+.4f}, R−A {D['phi'][k]['R_minus_A']:+.4f})"
              for k in SEEDS),
          "- equal compute (CT − A mean depth per modality, flag beyond 0.10): " + "; ".join(
              f"CT{k} flag {D['equal_compute'][f'CT{k}']['flag']}: " + ", ".join(
                  f"{m} {d:+.3f}" for m, d in D['equal_compute'][f'CT{k}']['mean_depth_diff'].items()) for k in SEEDS),
          "- beside (descriptive only): " + ", ".join(
              f"{X} E1 {b['E1']:.4f}" + (f" map3 {b['map3']:.4f}" if "map3" in b else "") for X, b in D["beside"].items())]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ GR5, GR6 and the stored
def selfcheck_stored() -> dict:
    """GR5 and GR6 on the stored A-mx and R-mx runs against Read-1's c12.json, each with its control; the E1 measure and
    the seed gaps against the stored summaries."""
    c12 = json.loads(C12.read_text())
    T = {X: table(p) for X, p in DS_RUNS.items()}
    w = {"plateau_990_2970": (990, 2970), "late_1980_3300": (1980, 3300)}
    out = {"checks": []}

    def ck(name, ok, detail=None):
        out["checks"].append({"check": name, "ok": bool(ok), "detail": detail})

    for pair, (x, y) in (("a_mx_43_vs_42", ("A43", "A42")), ("r_mx_43_vs_42", ("R43", "R42"))):
        for wn, (a, b) in w.items():
            r = c1_pair(win_table(T[x], a, b), win_table(T[y], a, b))
            s = c12["c1"][pair][wn]
            d = max(abs(r["rho"] - s["rho"]), abs(r["max_abs"] - s["max_abs_delta"]))
            ck(f"GR5 C1 {pair} {wn} reproduces c12.json (rho, max |d|)", d <= 1e-9, d)
    # GR5's control: A43's depth shares shifted by one update
    t = dict(T["A43"])
    t["md"] = np.roll(T["A43"]["md"], 1, axis=0)
    t["n"] = np.roll(T["A43"]["n"], 1, axis=0)
    r = c1_pair(win_table(t, 990, 2970), win_table(T["A42"], 990, 2970))
    s = c12["c1"]["a_mx_43_vs_42"]["plateau_990_2970"]
    d = max(abs(r["rho"] - s["rho"]), abs(r["max_abs"] - s["max_abs_delta"]))
    ck("GR5 control: A43 shifted by one update does not reproduce c12.json", d > 1e-9, d)
    # GR6: Read-1's point C2 (1980-2640 and 2970-3300)
    for X in ("A42", "A43", "R42", "R43"):
        p = c2_point(T[X], (1980, 2640), (2970, 3300))
        s = c12["c2"][X]["delta"]
        d = max(abs(p[m] - s[m]) for m in SLOTS)
        ck(f"GR6 C2 {X}: point differences reproduce c12.json", d <= 1e-9, d)
    # GR6's control: BEN's anneal moved by +0.31 fails the rule's C2
    t = dict(T["A42"])
    md = T["A42"]["md"].copy()
    an = (T["A42"]["steps"] >= 2971) & (T["A42"]["steps"] <= 3300)
    md[an, SLOTS.index("BEN")] += 0.31
    t["md"] = md
    c = c2_run(t)
    ck("GR6 control: A42 with BEN's anneal moved by +0.31 fails C2", not c["stable"], c["slots"]["BEN"]["state"])
    # the E1 measure and the seed gaps
    summ = {**json.loads(E1_SUMMARY["read1"].read_text())["pooled"], **json.loads(E1_SUMMARY["m3"].read_text())["pooled"]}
    alias = {"U242": "U2", "V842": "V8_42", "V843": "V8_43", "U243": "U2_43"}
    for X, d0 in E1_STORE.items():
        e = e1_load(d0)
        ck(f"E1 {X} reproduces its stored pooled CE", abs(e["e1"] - summ[alias.get(X, X)]) <= 1e-12,
           e["e1"] - summ[alias.get(X, X)])
    meas = {X: {"E1": e1_load(E1_STORE[X])["e1"], "map3": map3(logged(COMP_RUNS[X], 3300))} for X in E1_STORE}
    gp = gaps(meas)
    # the E1 gaps against the note's (§6, 4 decimals); every gap against mor-warmup's stored read (the same measures,
    # computed independently on 16 Dec), to 1e-12. The note's map3 gaps were taken from 4-decimal map3 values: §14.
    want = {"A": 0.0075, "R": 0.0170, "V8": 0.0171, "V5": 0.0171}
    d = max(abs(round(gp["E1"][X], 4) - want[X]) for X in want)
    ck("the E1 seed gaps reproduce the note's (§6, to 4 decimals)", d == 0, {X: gp["E1"][X] for X in want})
    wu = json.loads(WU_READ.read_text())["verdict"]["990"]["compare"]
    d = max(abs(gp[m][X] - wu[X][m]["gap"]) for m in ("E1", "map3") for X in ("A", "R", "V5", "V8"))
    ck("every seed gap reproduces mor-warmup's stored read (16 Dec) to 1e-12", d <= 1e-12, d)
    gp_c = gaps({**meas, "A43": {**meas["A43"], "map3": meas["A43"]["map3"] + 1e-4}})
    d = max(abs(gp_c[m][X] - wu[X][m]["gap"]) for m in ("E1", "map3") for X in ("A", "R", "V5", "V8"))
    ck("its control: A43's map3 moved by 1e-4 does not reproduce it", d > 1e-12, d)
    out["ok"] = all(c["ok"] for c in out["checks"])
    return out


# ------------------------------------------------------------------------------------------------ selftest
def selftest(out_dir: Path | None) -> int:
    from eo.train import code_table as CT
    res = []

    def ck(name, ok, detail=None):
        res.append({"check": name, "ok": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail is not None else ""))

    sc = selfcheck_stored()
    for c in sc["checks"]:
        ck(c["check"], c["ok"], c["detail"] if not isinstance(c["detail"], dict) else None)
    A42, R42, A43 = e1_load(E1_STORE["A42"]), e1_load(E1_STORE["R42"]), e1_load(E1_STORE["A43"])
    # GR1, GR2 on stored arrays
    g1 = gr1(A43, A42)
    ck("GR1 on A43's stored arrays (the same rows) and its control", g1["ok"] and g1["control_rolled_differs"], g1)
    g2 = gr2(A43, R42["metrics"])
    ck("GR2 on A43's stored arrays and its control (R42's metrics.json fails)",
       g2["ok"] and g2["control_other_metrics_fails"], g2)
    # GR3: a planted table run (A42's arrays with the table's depths written at the image-input positions)
    tab = CT.read(REPO / TABLE[42][0], sha256=TABLE[42][1], n=3)
    idd = tab["id_depth"].numpy()
    P = dict(A42)
    P["depth"] = A42["depth"].copy()
    r, t, ids = image_input_positions(A42)
    P["depth"][r, t] = idd[ids] + 1
    g3 = gr3(P, idd, control=R42)
    ck("GR3 on a planted table run, and its control (R42's stored depths agree below half)",
       g3["ok"] and g3["control_below_half"], {k: g3[k] for k in ("positions", "agree", "control_agree")})
    P2 = dict(P)
    P2["depth"] = P["depth"].copy()
    P2["depth"][r[100], t[100]] = 1 + (P["depth"][r[100], t[100]] % 3)
    g3b = gr3(P2, idd)
    ck("GR3 control: one planted position moved fails", not g3b["ok"], g3b["n_disagree"])
    ck("GR3's positions are input cells 0..194: 195 per image block of each row", len(ids) % 195 == 0, len(ids))
    # GR4's comparison: A42 against itself passes; R42 against A42 fails (the control)
    ck("GR4's comparison: A42's stored arrays against themselves pass", gr4_compare(A42, A42)["ok"])
    g4c = gr4_compare(R42, A42)
    ck("GR4 control: R42's stored arrays fail against A42's", not g4c["ok"],
       {k: g4c[k] for k in ("ce_max_abs", "depth_identical", "pooled_equal_6dp")})
    # the verdict functions on planted values
    ga = 0.0075
    cases = [({42: -0.0100, 43: -0.0080}, "CT gains over A"), ({42: 0.0050, 43: -0.0010}, "CT reaches A"),
             ({42: 0.0075, 43: 0.0075}, "CT reaches A"), ({42: 0.0076, 43: 0.0200}, "CT falls short of A"),
             ({42: 0.0076, 43: 0.0010}, "not settled"), ({42: -0.0075, 43: -0.0100}, "CT reaches A")]
    for d, want in cases:
        got = question(d, ga)["verdict"]
        ck(f"question verdict on planted delta {d}: {want}", got == want, got)
    meas = {f"{X}{k}": {"E1": 5.65, "map3": 1.0} for X in ("A", "R", "V8") for k in SEEDS}
    meas["A43"] = {"E1": 5.66, "map3": 1.01}
    meas["V5"] = {"E1": 5.69, "map3": 1.0}
    gp = gaps(meas)
    ctv = {42: {"E1": 5.63, "map3": 1.0}, 43: {"E1": 5.64, "map3": 1.0}}
    cm = {X: {m: compare(ctv, meas, gp, X, m) for m in ("E1", "map3")} for X in ("A", "R", "V5", "V8")}
    ck("compare on planted values: E1 gain over A (gap 0.01), map3 level", cm["A"]["E1"]["state"] == "gain"
       and cm["A"]["map3"]["state"] == "level", (cm["A"]["E1"]["d"], gp["E1"]["A"]))
    c1p = {"passes": True}
    c2p = {k: {"stable": True} for k in SEEDS}
    ck("router variant: works and carries the claim on planted passes", router_variant(c1p, c2p, cm)["works"]
       and router_variant(c1p, c2p, cm)["carries_claim"])
    ck("router variant control: a C1 fail cannot work", not router_variant({"passes": False}, c2p, cm)["works"])
    # §5's check on a stored learned run: A42's slots are not a code table's load
    tA = table(DS_RUNS["A42"])
    shares42 = table_train_shares(42)
    late = win_shares(tA, 1980, 3300)
    dev = {m: float(np.max(np.abs(np.subtract(late[m], shares42[m])))) for m in SLOT_CHECK}
    ck("§5's late-load check, control: A42's own learned run fails it against ct_s42's load (it can fail)",
       any(v > LOAD_BAND for v in dev.values()), {m: round(v, 3) for m, v in dev.items()})
    ok = all(c["ok"] for c in res)
    print(f"selftest: {sum(c['ok'] for c in res)} of {len(res)} pass")
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "selftest.json").write_text(json.dumps({"when": time.strftime("%F %T %Z"), "ok": ok,
                                                                 "checks": res}, indent=1, default=str) + "\n")
    return 0 if ok else 1


def treecheck(a) -> int:
    """GR4: E1_ROOT/e1_A42 (scored from tree_ct) against Read-1's stored arrays; control: R42's stored against A42's."""
    E = Path(a.e1)
    x = e1_load(E / "e1_A42")
    ref = e1_load(E1_STORE["A42"])
    r = gr4_compare(x, ref)
    c = gr4_compare(e1_load(E1_STORE["R42"]), ref)
    res = {"when": time.strftime("%F %T %Z"), "scored": x["dir"], "stored": ref["dir"], "precision": x["precision"],
           "gpu": x["gpu"], "result": r, "control_R42_fails": not c["ok"], "control": c}
    res["ok"] = bool(r["ok"] and not c["ok"] and x["precision"] == "fp32")
    (Path(a.out) if a.out else E).mkdir(parents=True, exist_ok=True)
    (Path(a.out or E) / "treecheck.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps(res, indent=1, default=str))
    return 0 if res["ok"] else 1


# ======================================================================================== the third seed (note §22)
# A44 (A-mx at seed 44) and CT44 (ct_s44 drawn at A44's E1 load), read with CT42 and CT43 by the rule of note §22
# (2026-12-22 11:47 CET) and its clarifications §22.6 (12:13 CET), written before any seed-44 E1 number existed.
SEEDS3 = (42, 43, 44)
S44 = {"commit": "81c6c79b7646693944e5c2e44bc1a0824215cca8",
       "manifest_a44": "0a7f976bb84d7dd1b2e6308d2df3735eed51e999c6579c14a43fc7558312b301",
       "record": "592fe708090429e65857280f0efa266084488dbb784b86c1a59f40135feb9885",
       "table44": "eo/train/code_tables/ct_s44.json"}
MANIFEST_CT44 = Path("/data/enric/rcp_mormx/mor_s44/MANIFEST_ct44.txt")
READ2 = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/mor-codetable/read/read.json")


def r4(x: float) -> float:
    return round(x, 4)


def gaps3(meas: dict) -> dict:
    """§22.2, §22.3, §22.6: gap_A = the mean of the three pairwise |A_i - A_j|; R's and V8's the two-seed |X43 - X42|;
    V5's the largest of those three, per measure. The two-seed gap_A beside."""
    g = {}
    for m in ("E1", "map3"):
        a = [meas[f"A{k}"][m] for k in SEEDS3]
        g[m] = {"A": float(np.mean([abs(a[0] - a[1]), abs(a[0] - a[2]), abs(a[1] - a[2])])),
                "R": abs(meas["R43"][m] - meas["R42"][m]), "V8": abs(meas["V843"][m] - meas["V842"][m])}
        g[m]["V5"] = max(g[m]["A"], g[m]["R"], g[m]["V8"])
        g[m]["A_two_seed"] = abs(meas["A43"][m] - meas["A42"][m])
    return g


def compare3(ct: dict, meas: dict, gp: dict, X: str, m: str) -> dict:
    """§22.3: d_k = CT_k - X_k where X has seed k, else CT_k - the mean of X's seeds 42 and 43 ("unpaired"); V5's one
    seed for every k. gain iff the mean d < -g and at least two of three d_k < -g; behind iff the mean d > +g and at
    least two of three d_k > +g; level otherwise. At 4 decimals, strict (§22.6)."""
    d, unpaired = {}, []
    for k in SEEDS3:
        if X == "V5":
            ref = meas["V5"][m]
        elif f"{X}{k}" in meas:
            ref = meas[f"{X}{k}"][m]
        else:
            ref = float(np.mean([meas[f"{X}{j}"][m] for j in (42, 43)]))
            unpaired.append(k)
        d[k] = ct[k][m] - ref
    g = gp[m][X]
    dm = float(np.mean([d[k] for k in SEEDS3]))
    n_gain = int(sum(r4(d[k] + g) < 0 for k in SEEDS3))
    n_behind = int(sum(r4(d[k] - g) > 0 for k in SEEDS3))
    gain = r4(dm + g) < 0 and n_gain >= 2
    behind = r4(dm - g) > 0 and n_behind >= 2
    return {"d": d, "gap": g, "mean_d": dm, "n_gain": n_gain, "n_behind": n_behind, "unpaired": unpaired,
            "state": "gain" if gain else "behind" if behind else "level"}


def question3(delta: dict, gap_a: float, a_e1_state: str | None = None) -> dict:
    """§22.2: within_k iff delta_k <= gap; reaches iff the mean delta <= gap and at least two of three are within; falls
    short iff the mean delta > gap and at least two of three are beyond; not settled otherwise (the mean and the
    majority disagree). "CT gains over A" iff it reaches and §22.3 gives A a gain on E1 (§22.6). At 4 decimals."""
    within = {k: bool(r4(delta[k] - gap_a) <= 0) for k in SEEDS3}
    dm = float(np.mean([delta[k] for k in SEEDS3]))
    mean_within = bool(r4(dm - gap_a) <= 0)
    nw = int(sum(within.values()))
    nb = len(SEEDS3) - nw
    if mean_within and nw >= 2:
        v = "CT gains over A" if a_e1_state == "gain" else "CT reaches A"
    elif not mean_within and nb >= 2:
        v = "CT falls short of A"
    else:
        v = "not settled"
    return {"verdict": v, "delta": delta, "mean_delta": dm, "gap_A": gap_a, "within": within,
            "beyond": {k: not within[k] for k in SEEDS3}, "n_within": nw, "n_beyond": nb, "mean_within": mean_within}


def router_variant3(c1v: dict, c2v: dict, cmp: dict) -> dict:
    """§22.4 with §22.6: works iff C1 passes on at least one pair of CT seeds, C2 on every CT run, and CT gains over A on
    one measure without being behind on the other (§22.3's rule); the strict reading, C1 on every pair, beside."""
    pairs = {p: bool(v.get("passes")) for p, v in c1v.items()}
    c1_any, c1_all = any(pairs.values()), all(pairs.values())
    c2p = all(c2v[k]["stable"] for k in SEEDS3)
    A = {m: cmp["A"][m]["state"] for m in ("E1", "map3")}
    over_a = any(A[m] == "gain" and A[o] != "behind" for m, o in (("E1", "map3"), ("map3", "E1")))
    works = bool(c1_any and c2p and over_a)
    claim = bool(works and any(cmp[X][m]["state"] == "gain" for X in ("R", "V5", "V8") for m in ("E1", "map3")))
    return {"C1_pairs": pairs, "C1_verdict": "passes on at least one pair" if c1_any else "fails on every pair",
            "C1_strict_every_pair": c1_all, "C2_verdict": "pass" if c2p else "fail", "over_A": A,
            "gain_over_A_without_behind": over_a, "works": works, "carries_claim": claim,
            "works_strict": bool(c1_all and c2p and over_a)}


def weights_ok(w_dir: Path) -> dict:
    """checkpoint-3300's files against the run's SHA256SUMS (gr0's first part): every listed file here and matching, no
    file here unlisted."""
    sums = {}
    for ln in (Path(w_dir) / "SHA256SUMS").read_text().splitlines():
        if ln.strip():
            h, f = ln.split(None, 1)
            sums[f.strip().lstrip("*")] = h
    listed = {f: h for f, h in sums.items() if f.startswith("./checkpoint-3300/")}
    bad = [f for f, h in listed.items() if not (Path(w_dir) / f).is_file() or sha256_file(Path(w_dir) / f) != h]
    here = sorted("./" + str(p.relative_to(w_dir)) for p in (Path(w_dir) / "checkpoint-3300").rglob("*") if p.is_file())
    unlisted = [f for f in here if f not in sums]
    return {"ok": bool(listed) and not bad and not unlisted, "files_listed": len(listed), "bad": bad, "unlisted": unlisted}


def ga44(run_dir: Path, w_dir: Path) -> dict:
    """§22.5's "A44 counts": checkpoint-3300's files match SHA256SUMS; train_done.json names the seed-44 A run, its
    record, manifest and commit; temporal_data.json is the gate's seed-44 record; the pod's manifest copy is
    MANIFEST_a44's; the job log holds the pod's record check and a clean final sentinel; the sentinel never stopped; the
    trainer state is finite at 3300 with no identical successive evals; depth_shares.jsonl spans 1..3300."""
    rd = Path(run_dir)
    run = rd.name
    chk = {"weights": weights_ok(w_dir)["ok"]}
    td = json.loads((rd / "train_done.json").read_text()) if (rd / "train_done.json").is_file() else {}
    chk["train_done"] = (td.get("run") == run and td.get("arm") == "a" and td.get("seed") == 44
                         and td.get("record_sha256") == S44["record"] and td.get("manifest_sha256") == S44["manifest_a44"]
                         and td.get("commit") == S44["commit"] and td.get("config") == "eo_mor_mx/a_mx_s44")
    chk["record"] = (rd / "temporal_data.json").is_file() and sha256_file(rd / "temporal_data.json") == S44["record"]
    mc = rd / "joblogs" / f"mxa-{run}.manifest.txt"
    chk["manifest_copy"] = mc.is_file() and sha256_file(mc) == S44["manifest_a44"]
    jl = rd / "joblogs" / f"mxa-{run}.log"
    txt = jl.read_text() if jl.is_file() else ""
    chk["pod_record_check"] = f"temporal_data.json sha256 {S44['record']} = the gate's seed-44 record" in txt
    chk["final_sentinel_ok"] = "final sentinel read: OK" in txt
    sl = rd / "joblogs" / f"mxa-{run}.sentinel.log"
    chk["sentinel_never_stopped"] = (not (rd / "sentinel_stop.json").exists() and not (rd / "record_stop.json").exists()
                                     and sl.exists() and not any(" STOP" in ln for ln in sl.read_text().splitlines()))
    st = rd / "checkpoint-3300" / "trainer_state.json"
    lg, evals = [], {}
    if st.exists():
        h = json.loads(st.read_text())
        chk["global_step_3300"] = h.get("global_step") == 3300
        for e in h["log_history"]:
            lg += [v for k, v in e.items() if k in ("loss", "grad_norm") or (k.startswith("eval_") and k.endswith("_loss"))]
            ev = {k: v for k, v in e.items() if k.startswith("eval_") and k.endswith("_loss")}
            if ev:
                evals.setdefault(int(e["step"]), {}).update(ev)
    else:
        chk["global_step_3300"] = False
    chk["finite"] = bool(lg) and all(isinstance(v, (int, float)) and math.isfinite(v) for v in lg)
    ks = sorted(evals)
    chk["no_identical_successive_evals"] = bool(len(ks) >= 2 and not [(a, b) for a, b in zip(ks, ks[1:])
                                                                       if evals[a] == evals[b]])
    t = table(rd)
    chk["depth_shares_span"] = bool(len(t["steps"]) == 3300 and int(t["steps"][0]) == 1 and int(t["steps"][-1]) == 3300)
    return {"ok": all(chk.values()), "checks": chk, "train_done": td}


def gr2_either(e: dict, others: list) -> dict:
    """GR2 with its control over the other seeds' metrics.json (note §22.6, 12:22 CET): the control fires if any of them
    fails the tolerance. A seed-44 run could sit within R1_TOL of one other seed on every modality; for CT42/CT43 the
    list is the one run the two-seed read used, so their gate is unchanged."""
    gs = [gr2(e, o["metrics"]) for o in others]
    out = dict(gs[0])
    out["control_other_metrics_fails"] = any(g["control_other_metrics_fails"] for g in gs)
    out["control_diffs"] = [g["control_diff"] for g in gs]
    return out


def two_seed_summary() -> dict | None:
    """The committed two-seed read's verdicts (§20), reported beside the three-seed ones (§22.3)."""
    if not READ2.is_file():
        return None
    v = json.loads(READ2.read_text())["verdict"]
    return {"question": v["question"]["verdict"], "delta": v["question"]["delta"], "gap_A": v["question"]["gap_A"],
            "comparisons": {X: {m: v["comparisons"][X][m]["state"] for m in ("E1", "map3")} for X in v["comparisons"]},
            "router_variant": {k: v["router_variant"][k] for k in ("C1_verdict", "C2_verdict", "works")}}


def read3(a) -> int:
    from eo.train import code_table as CT
    runs = {k: Path(v) for k, v in json.loads(a.runs).items()}
    wdirs = {k: Path(v) for k, v in json.loads(a.weights).items()}
    E = Path(a.e1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tags = sorted([f"CT{k}" for k in SEEDS3] + ["A44"])
    if sorted(runs) != tags or sorted(wdirs) != tags:
        raise SystemExit(f"--runs and --weights must name exactly {tags}")
    man_lines = [ln.split() for ln in MANIFEST_CT44.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    t44 = [h for h, p, _ in man_lines if p == S44["table44"]]
    if len(t44) != 1 or sha256_file(REPO / S44["table44"]) != t44[0]:
        raise SystemExit(f"{S44['table44']} is missing from the fork or differs from MANIFEST_ct44.txt's line")
    TABLE[44] = (S44["table44"], t44[0])
    man44 = sha256_file(MANIFEST_CT44)
    res = {"rule": "mor-codetable.md §22 (2026-12-22 11:47 CET) and §22.6 (12:13 CET), before any seed-44 E1 number; "
                   "§5, §6, §12-§15 for what they leave as before",
           "read_at": time.strftime("%F %T %Z"), "runs": {k: str(v) for k, v in runs.items()},
           "weights": {k: str(v) for k, v in wdirs.items()}, "table44": TABLE[44], "manifest_ct44": man44,
           "gates": {}, "counts": {}, "verdict": {}, "descriptive": {}}
    tc = E / "treecheck.json"
    res["gates"]["GR4"] = json.loads(tc.read_text()) if tc.exists() else {"ok": False, "why": f"no {tc}"}
    e1 = {X: e1_load(d) for X, d in E1_STORE.items()}
    for X, d in E1_BESIDE.items():
        if (d / "checkpoint-3300" / "metrics.json").exists():
            e1[X] = e1_load(d)
    e1["A44"] = e1_load(E / "e1_A44")
    tabs, T = {}, {}
    for k in SEEDS3:
        tag = f"CT{k}"
        ctl = e1["R43" if k == 44 else f"R{k}"]
        tabs[k] = CT.read(REPO / TABLE[k][0], sha256=TABLE[k][1], n=3)
        e1[tag] = e1_load(E / f"e1_{tag}")
        res["gates"][f"GR0_{tag}"] = gr0(runs[tag], wdirs[tag], k, man44 if k == 44 else MANIFEST_SHA)
        res["gates"][f"GR1_{tag}"] = gr1(e1[tag], e1["A42"])
        res["gates"][f"GR2_{tag}"] = gr2_either(e1[tag], [e1["R42"], e1["R43"]] if k == 44 else [ctl])
        res["gates"][f"GR3_{tag}"] = gr3(e1[tag], tabs[k]["id_depth"].numpy(), control=ctl)
        res["gates"][f"E1_precision_{tag}"] = {"ok": e1[tag]["precision"] == "fp32" and "TITAN X" in str(e1[tag]["gpu"]),
                                               "precision": e1[tag]["precision"], "gpu": e1[tag]["gpu"]}
        T[k] = table(runs[tag])
        res["counts"][tag] = counts_ok(runs[tag], k, T[k], table_train_shares(k))
    res["gates"]["GA44"] = ga44(runs["A44"], wdirs["A44"])
    res["gates"]["GR1_A44"] = gr1(e1["A44"], e1["A42"])
    res["gates"]["GR2_A44"] = gr2_either(e1["A44"], [e1["A42"], e1["A43"]])
    res["gates"]["E1_precision_A44"] = {"ok": e1["A44"]["precision"] == "fp32" and "TITAN X" in str(e1["A44"]["gpu"]),
                                        "precision": e1["A44"]["precision"], "gpu": e1["A44"]["gpu"]}
    sc = selfcheck_stored()
    res["gates"]["GR5_GR6_and_stored"] = sc
    gate_ok = all(v.get("ok", False) and all(v.get(c, True) for c in ("control_rolled_differs",
                                                                       "control_other_metrics_fails",
                                                                       "control_below_half"))
                  for k, v in res["gates"].items() if k != "GR5_GR6_and_stored") and sc["ok"]
    res["gates_pass"] = bool(gate_ok)
    if not gate_ok:
        (out / "read3.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
        print("a gate of the three-seed read FAILED: nothing read past it;", out / "read3.json")
        return 1
    meas = {}
    for X, rd in COMP_RUNS.items():
        lg = logged(rd, 3300)
        meas[X] = {"E1": e1[X]["e1"], "map3": map3(lg) if lg else float("nan")}
    lg = logged(runs["A44"], 3300)
    meas["A44"] = {"E1": e1["A44"]["e1"], "map3": map3(lg) if lg else float("nan")}
    ct = {}
    for k in SEEDS3:
        lg = logged(runs[f"CT{k}"], 3300)
        ct[k] = {"E1": e1[f"CT{k}"]["e1"], "map3": map3(lg) if lg else float("nan")}
    gp = gaps3(meas)
    res["measures"] = {"comparators": meas, "CT": {f"CT{k}": ct[k] for k in SEEDS3}, "gaps": gp}
    cmp = {X: {m: compare3(ct, meas, gp, X, m) for m in ("E1", "map3")} for X in ("A", "R", "V5", "V8")}
    pair = {k: e1_paired(e1[f"CT{k}"], e1[f"A{k}"]) for k in SEEDS3}
    delta = {k: pair[k]["diff"] for k in SEEDS3}
    q = question3(delta, gp["E1"]["A"], cmp["A"]["E1"]["state"])
    q["paired_ci95"] = {k: pair[k]["ci95"] for k in SEEDS3}
    q["two_seed_gap_A"] = gp["E1"]["A_two_seed"]
    res["verdict"]["question"] = q
    res["verdict"]["comparisons"] = cmp
    c1v = {f"{x}-{y}": c1(T[x], T[y]) for x, y in ((42, 43), (42, 44), (43, 44))}
    c2v = {k: c2_run(T[k]) for k in SEEDS3}
    res["verdict"]["C1"] = c1v
    res["verdict"]["C2"] = c2v
    res["verdict"]["router_variant"] = router_variant3(c1v, c2v, cmp)
    res["verdict"]["all_runs_count"] = all(res["counts"][f"CT{k}"]["counts"] for k in SEEDS3)
    res["verdict"]["two_seed_beside"] = two_seed_summary()
    D = res["descriptive"]
    D["paired_e1"] = {f"CT{k} - A{k}": e1_paired(e1[f"CT{k}"], e1[f"A{k}"]) for k in SEEDS3}
    D["paired_e1"].update({f"CT{k} - {X}{k}": e1_paired(e1[f"CT{k}"], e1[f"{X}{k}"]) for k in (42, 43) for X in ("R", "V8")})
    D["paired_e1"].update({f"CT{k} - V5": e1_paired(e1[f"CT{k}"], e1["V5"]) for k in SEEDS3})
    D["paired_e1"]["A44 - A42"] = e1_paired(e1["A44"], e1["A42"])
    D["paired_e1"]["A44 - A43"] = e1_paired(e1["A44"], e1["A43"])
    phi = {}
    for k in (42, 43):
        rc = e1_paired(e1[f"R{k}"], e1[f"CT{k}"])["diff"]
        ra = e1_paired(e1[f"R{k}"], e1[f"A{k}"])["diff"]
        phi[k] = {"R_minus_CT": rc, "R_minus_A": ra, "phi": rc / ra if ra else float("nan"), "paired": True}
    rbar = float(np.mean([e1["R42"]["e1"], e1["R43"]["e1"]]))
    rc, ra = rbar - e1["CT44"]["e1"], rbar - e1["A44"]["e1"]
    phi[44] = {"R_minus_CT": rc, "R_minus_A": ra, "phi": rc / ra if ra else float("nan"), "paired": False,
               "R": "the mean of R42's and R43's pooled E1 (unpaired, §22.4)"}
    D["phi"] = phi
    D["per_modality_e1"] = {X: per_mod(e1[X]) for X in [f"CT{k}" for k in SEEDS3] + ["A42", "A43", "A44", "R42", "R43"]}
    eqc = {}
    for k in SEEDS3:
        oc, oa = own_shares(e1[f"CT{k}"]), own_shares(e1[f"A{k}"])
        diff = {m: oc[m]["mean"] - oa[m]["mean"] for m in oc if m in oa}
        eqc[f"CT{k}"] = {"CT": oc, "A": oa, "mean_depth_diff": diff,
                         "flag": any(abs(v) > EQ_COMPUTE for v in diff.values()),
                         "body_mean_depth": {"CT": e1[f"CT{k}"]["metrics"]["modes"]["router"].get("mean_depth_body"),
                                             "A": e1[f"A{k}"]["metrics"]["modes"]["router"].get("mean_depth_body")}}
    D["equal_compute"] = eqc
    D["training_load"] = {f"CT{k}": {w: win_shares(T[k], *windows()[w]) for w in ("plateau", "late", "anneal")}
                          for k in SEEDS3}
    D["training_table"] = {f"CT{k}": {w: win_table(T[k], *windows()[w]) for w in ("plateau", "late", "anneal")}
                           for k in SEEDS3}
    D["beside"] = {X: {"E1": e1[X]["e1"]} for X in ("U242", "U243", "HX990_42", "HX990_43") if X in e1}
    for X in ("U242", "U243"):
        lg = logged(COMP_RUNS[X], 3300)
        if lg:
            D["beside"][X]["map3"] = map3(lg)
    (out / "read3.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (out / "read3.md").write_text(report3(res) + "\n")
    print(report3(res))
    return 0


def report3(res: dict) -> str:
    q = res["verdict"]["question"]
    cmp = res["verdict"]["comparisons"]
    rv = res["verdict"]["router_variant"]
    gp = res["measures"]["gaps"]
    L = [f"# mor-codetable's three-seed read ({res['read_at']})", "",
         f"Rule: {res['rule']}.", "",
         f"## The question: {q['verdict']}", "",
         f"gap_A (three seeds, the mean of the pairwise |A_i - A_j| on E1) = {q['gap_A']:.6f} (two-seed {q['two_seed_gap_A']:.6f}); "
         f"mean delta = {q['mean_delta']:+.6f} ({'within' if q['mean_within'] else 'beyond'}); "
         f"{q['n_within']} of 3 seeds within.", "",
         "| seed | CT - A on E1 | paired 95% interval | within gap_A |", "|---|---|---|---|"]
    for k in SEEDS3:
        lo, hi = q["paired_ci95"][k]
        L.append(f"| {k} | {q['delta'][k]:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {'yes' if q['within'][k] else 'no'} |")
    L += ["", "## The comparators (§22.3: mean and two of three; seed 44 against R's and V8's two-seed mean, unpaired)", "",
          "| X | measure | d_42 | d_43 | d_44 | mean d | gap | state |", "|---|---|---|---|---|---|---|---|"]
    for X in ("A", "R", "V5", "V8"):
        for m in ("E1", "map3"):
            c = cmp[X][m]
            u = lambda k: " (unpaired)" if k in c["unpaired"] else ""
            L.append(f"| {X} | {m} | {c['d'][42]:+.4f} | {c['d'][43]:+.4f} | {c['d'][44]:+.4f}{u(44)} | {c['mean_d']:+.4f} | "
                     f"{c['gap']:.4f} | {c['state']} |")
    L += ["", f"gaps: E1 {json.dumps({k: round(v, 6) for k, v in gp['E1'].items()})}; map3 "
              f"{json.dumps({k: round(v, 6) for k, v in gp['map3'].items()})}", "",
          "## §6.0 with three seeds (§22.4)", "",
          f"C1 by pair: {rv['C1_pairs']} -> {rv['C1_verdict']} (strict, every pair: {rv['C1_strict_every_pair']}); "
          f"C2: {rv['C2_verdict']}; over A: {rv['over_A']}; works: {rv['works']} (strict: {rv['works_strict']}); "
          f"carries a claim: {rv['carries_claim']}.", ""]
    tb = res["verdict"].get("two_seed_beside")
    if tb:
        L += [f"Beside, the two-seed read (§20): {tb['question']} (delta {tb['delta']}, gap {tb['gap_A']:.6f}); "
              f"comparisons {tb['comparisons']}.", ""]
    phi = res["descriptive"]["phi"]
    L += ["## Descriptive", "",
          "phi (CT's share of A's edge over R): " + "; ".join(
              f"{k}: {phi[k]['phi']:.3f}{'' if phi[k]['paired'] else ' (R: two-seed mean, unpaired)'}" for k in SEEDS3), ""]
    return "\n".join(L)


def selftest3(out_dir: Path | None) -> int:
    """The three-seed rule on planted values (§22.2's worked thresholds, the comparators' unpaired rows, the router
    variant), each family with a control that a wrong rule (both or every seed instead of two of three) fails."""
    res = []

    def ck(name, ok, detail=None):
        res.append({"check": name, "ok": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail is not None else ""))

    # gaps3 on planted A's: pairwise 0.010, 0.004, 0.006 -> 0.006667
    meas = {"A42": {"E1": 5.650, "map3": 1.0}, "A43": {"E1": 5.660, "map3": 1.0}, "A44": {"E1": 5.654, "map3": 1.0},
            "R42": {"E1": 5.70, "map3": 1.10}, "R43": {"E1": 5.72, "map3": 1.11}, "V842": {"E1": 5.60, "map3": 0.98},
            "V843": {"E1": 5.61, "map3": 0.99}, "V5": {"E1": 5.69, "map3": 1.02}}
    gp = gaps3(meas)
    ck("gaps3: gap_A is the mean of the three pairwise distances (0.010, 0.004, 0.006 -> 0.006667)",
       abs(gp["E1"]["A"] - 0.02 / 3) < 1e-12, gp["E1"]["A"])
    ck("gaps3: V5's gap is the largest of A's, R's and V8's; the two-seed gap_A beside",
       gp["E1"]["V5"] == max(gp["E1"]["A"], gp["E1"]["R"], gp["E1"]["V8"]) and abs(gp["E1"]["A_two_seed"] - 0.01) < 1e-12,
       {k: round(v, 6) for k, v in gp["E1"].items()})
    # question3 at §22.2's worked thresholds: delta_42 = +0.009228, delta_43 = -0.000008, g = 0.005020
    d42, d43, g = 0.009228, -0.000008, 0.005020
    thr = 3 * g - (d42 + d43)                                   # 0.005840: falls short above, not settled at or below
    # at 4 decimals (§22.6) the mean is beyond only from g + 0.00005: falls short from delta_44 ~ 0.00599, not 0.00584
    cases = [(0.0040, "CT reaches A"), (0.005020, "CT reaches A"), (0.0055, "not settled"), (round(thr, 6), "not settled"),
             (0.0059, "not settled"), (0.0061, "CT falls short of A"), (0.0300, "CT falls short of A"),
             (-0.0300, "CT reaches A")]
    for d44, want in cases:
        got = question3({42: d42, 43: d43, 44: d44}, g)["verdict"]
        ck(f"question3 at g = {g}: delta_44 = {d44:+.6f} -> {want}", got == want, got)
    ck("question3: 'CT gains over A' needs §22.3's E1 gain over A as well",
       question3({42: -0.02, 43: -0.02, 44: -0.02}, g, "gain")["verdict"] == "CT gains over A"
       and question3({42: -0.02, 43: -0.02, 44: -0.02}, g, "level")["verdict"] == "CT reaches A")
    # the g >= delta_42 branch: seed 42 within; reaches iff delta_44 <= 3g - 0.009220, else not settled
    g2 = 0.0100
    t2 = 3 * g2 - (d42 + d43)
    ck("question3, g >= delta_42: delta_44 = 0.0150 beyond, mean within -> reaches (two of three within)",
       question3({42: d42, 43: d43, 44: 0.0150}, g2)["verdict"] == "CT reaches A", round(t2, 6))
    ck("question3, g >= delta_42: delta_44 above 3g - 0.009220 -> not settled",
       question3({42: d42, 43: d43, 44: round(t2 + 0.0002, 6)}, g2)["verdict"] == "not settled")
    ck("question3: two beyond and the mean within -> not settled",
       question3({42: 0.0060, 43: 0.0060, 44: -0.0100}, g)["verdict"] == "not settled")
    ck("question3: rounding at 4 decimals (delta 0.00504 at g 0.00500 is within)",
       question3({42: 0.00504, 43: 0.00504, 44: 0.00504}, 0.00500)["n_within"] == 3)

    def both_rule(delta, gap):                                  # control: §6's two-seed "all" rule applied to three
        w = [r4(delta[k] - gap) <= 0 for k in SEEDS3]
        return "CT reaches A" if all(w) else "CT falls short of A" if not any(w) else "not settled"
    wrong = [d44 for d44, want in cases if both_rule({42: d42, 43: d43, 44: d44}, g) != want]
    ck("question3 control: §6's 'every seed' rule applied to three seeds misses planted cases", len(wrong) > 0, wrong)
    # compare3: CT gains over A on two of three with the mean beyond the gap; seed 44 unpaired for R and V8
    ctv = {42: {"E1": 5.640, "map3": 1.0}, 43: {"E1": 5.645, "map3": 1.0}, 44: {"E1": 5.650, "map3": 1.0}}
    c = compare3(ctv, meas, gp, "A", "E1")
    ck("compare3 vs A: d = (-0.010, -0.015, -0.004), mean -0.00967 < -g (0.00667): gain, two of three", c["state"] == "gain",
       (c["d"], round(c["gap"], 6), c["n_gain"]))
    cr = compare3(ctv, meas, gp, "R", "E1")
    ck("compare3 vs R: seed 44 against R's two-seed mean, marked unpaired",
       cr["unpaired"] == [44] and abs(cr["d"][44] - (5.650 - 5.71)) < 1e-12, cr["d"])
    cv5 = compare3(ctv, meas, gp, "V5", "E1")
    ck("compare3 vs V5: every seed against V5's one seed, none marked unpaired", cv5["unpaired"] == []
       and all(abs(cv5["d"][k] - (ctv[k]["E1"] - 5.69)) < 1e-12 for k in SEEDS3))
    cb = compare3({42: {"E1": 5.658, "map3": 1}, 43: {"E1": 5.668, "map3": 1}, 44: {"E1": 5.634, "map3": 1}}, meas, gp, "A", "E1")
    ck("compare3: d = (+0.008, +0.008, -0.020), two of three behind but the mean within the gap -> level", cb["state"] == "level",
       (cb["d"], round(cb["mean_d"], 5), cb["n_behind"]))
    # router_variant3
    c1v = {"42-43": {"passes": False}, "42-44": {"passes": True}, "43-44": {"passes": False}}
    c2v = {k: {"stable": True} for k in SEEDS3}
    cm = {"A": {"E1": {"state": "gain"}, "map3": {"state": "level"}}, "R": {"E1": {"state": "gain"}, "map3": {"state": "level"}},
          "V5": {"E1": {"state": "level"}, "map3": {"state": "level"}}, "V8": {"E1": {"state": "level"}, "map3": {"state": "level"}}}
    rv = router_variant3(c1v, c2v, cm)
    ck("router_variant3: C1 on one pair, C2 on all, a gain over A without behind -> works; strict reading does not",
       rv["works"] and not rv["works_strict"] and rv["carries_claim"], rv)
    cm2 = {**cm, "A": {"E1": {"state": "gain"}, "map3": {"state": "behind"}}}
    ck("router_variant3 control: a gain over A on E1 while behind on map3 does not work",
       not router_variant3(c1v, c2v, cm2)["works"])
    ck("router_variant3 control: C1 failing on every pair does not work",
       not router_variant3({p: {"passes": False} for p in c1v}, c2v, cm)["works"])
    ok = all(c["ok"] for c in res)
    print(f"selftest3: {sum(c['ok'] for c in res)} of {len(res)} pass")
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "selftest3.json").write_text(json.dumps({"when": time.strftime("%F %T %Z"), "ok": ok,
                                                                  "checks": res}, indent=1, default=str) + "\n")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest")
    s.add_argument("--out", type=Path, default=None)
    t = sub.add_parser("treecheck")
    t.add_argument("--e1", required=True)
    t.add_argument("--out", default=None)
    r = sub.add_parser("read")
    r.add_argument("--runs", required=True)
    r.add_argument("--weights", required=True)
    r.add_argument("--e1", required=True)
    r.add_argument("--out", required=True)
    s3 = sub.add_parser("selftest3")
    s3.add_argument("--out", type=Path, default=None)
    r3 = sub.add_parser("read3")
    r3.add_argument("--runs", required=True)
    r3.add_argument("--weights", required=True)
    r3.add_argument("--e1", required=True)
    r3.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest(a.out)
    if a.cmd == "selftest3":
        return selftest3(a.out)
    if a.cmd == "treecheck":
        return treecheck(a)
    if a.cmd == "read3":
        return read3(a)
    return read(a)


if __name__ == "__main__":
    raise SystemExit(main())
