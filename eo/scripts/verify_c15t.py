#!/usr/bin/env python
"""Paper C Thread 1, C1.5's test decodes: the CPU gate of the checkout that decodes them (`.venv`, CPU only).

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_c15t.py [--only Q1,Q3] [--tree <code_c15t>] [--commit <fork commit>]

Every test decode of C1.5 (S's specialists and M1''s five seeds; BEN, PASTIS-7, CloudSen12, KuroSiwo) runs from ONE
checkout, code_c15t: code_t1m, the checkout that decoded M1''s five seeds on val, plus one file,
eo/experiments/paper_c/c15t_ben_test.py (BEN v2 from prompts only). Each check runs IN that tree (a subprocess with the
tree on sys.path), so the gate tests the code that decodes, not this fork's. Q1-Q5, each with a control that must fail:
  Q1 the tree: code_c15t equals code_t1m file for file, plus exactly c15t_ben_test.py, which equals the fork commit's
     blob (control: code_t1ms, the checkout of S's map decodes, is not code_t1m);
  Q2 the models: S's specialists build bit-identically in code_c15t and in the checkouts that decoded them on val
     (code_t1ms: PASTIS-7, CloudSen12, KuroSiwo; code_a4bo3: BEN), and M1' in code_c15t and code_t1m. A model is the
     SHA-256 of its state dict, names, dtypes, shapes and bytes (control: another seed's specialist);
  Q3 the BEN decode: c15t_ben_test.py --role val equals benv2_opt_decode.py's `views` mode at view 0, run on the CPU
     in the same tree, array for array (rows, greedy, marginal, sample_freq, slot_mass), for an S row (81,296 ids) and
     for M1' (85,680); its npz holds those five arrays and no truth, its JSON no score (control: the script at --seed 1);
  Q4 BEN's test role: the prompts-only dataset serves exactly the index's 4,000 test rows, each labels19 -1 (the root
     holds no test label), refuses classes(), and its prompts are the root's S2/S1 tokens at the right ids, ending in
     BO_BEN; c15t_ben_test.py decodes 4 test rows on the CPU (controls: the dataset without prompts_only refuses the
     test role; the script refuses --role train);
  Q5 the maps' test role: for each task, SegDataset on T1's test root serves the root's views (3,968, 8,775, 2,000),
     and every prompt sampled is the same under two random contents put in place of the test map tokens, while the
     full sequence differs; and eval_seg.py generate --allow-test writes the same codes on the CPU from two copies of
     the root whose map tokens are random (controls: without allow_test the split is refused; the random maps reach
     the sequence). So generation does not depend on the test maps, whatever they hold.
Run with CUDA_VISIBLE_DEVICES= (refused otherwise). Nothing here reads a test label: Q4 checks that none is stored, and
Q5 reads the test maps' header (shape, dtype) and never their values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SNAP = Path("/data/enric/code_snapshots")
TWIN = lambda c: SNAP / c / "Mixture-of-Recursions-for-Vision"   # noqa: E731
C15T, T1M, T1MS, A4BO3 = TWIN("code_c15t"), TWIN("code_t1m"), TWIN("code_t1ms"), TWIN("code_a4bo3")
NEW = "eo/experiments/paper_c/c15t_ben_test.py"
RUNS = Path("/data/enric/runs/pretrain")
MAPBASE = RUNS / "a2_seg/base/b10cltrxnct_n6_ext_map_c_ckpt23680"       # S's map specialists' base (85,680)
BENBASE = RUNS / "a4_ben/base/b10cltrxnct_n6_ckpt23680"                 # S's BEN specialists' base (81,296)
MSTART = RUNS / "paper_c/base/b10cltrxnct_n6_ext_map_c_ckpt20720"       # M1''s start (85,680)
BENROOT = Path("/data/enric/data/geobench2/benv2/tok")
TESTROOT = Path("/data/enric/data/geobench2_test")
V = 85680
FULL = [f"model_config.vocab_size={V}", "finetune.regime=full"]
CFG = {"pastis": "eo_seg/s70j_b4375", "cloudsen12": "eo_seg/s70j3_c12_b4375", "kurosiwo": "eo_seg/umt_kurosiwo"}
NVIEWS = {"pastis": 496 * 8, "cloudsen12": 975 * 9, "kurosiwo": 2000}
S_RUN = {"pastis": ("a2_seg/t1msp7_s42_20261206_1325", "checkpoint-851"),
         "cloudsen12": ("a2_seg/t1msc12_s42_20261206_1325", "checkpoint-4125"),
         "kurosiwo": ("a2_seg/t1msks_s42_20261206_1325", "checkpoint-2250")}
S_P7_S43 = ("a2_seg/t1msp7_s43_20261206_1325", "checkpoint-814")
S_BEN = ("phase6/t1bs_s42_20261205_1312", "checkpoint-3756")
S_BEN_S45 = ("phase6/t1bs_s45_20261210_1405", "checkpoint-3443")
M_S43 = ("paper_c/t1m15_s43_20261211_1522", "checkpoint-3068")
PY = sys.executable
RESULTS = []
WORK = {"cwd": None}          # the subprocesses' cwd: main()'s scratch dir, so nothing is written into a twin


def ck(rel):
    return str(RUNS / rel[0] / rel[1])


def report(name, ok, detail):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def run_in(tree: Path, code: str, timeout: int = 3600) -> dict:
    """Run `code` in a fresh interpreter with `tree` first on sys.path (cwd: the scratch dir); its last stdout line is
    JSON."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", WANDB_MODE="disabled",
               PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    pre = f"import sys; sys.path.insert(0, {str(tree)!r}); sys.path.insert(1, {str(tree / 'eo/scripts')!r})\n"
    p = subprocess.run([PY, "-c", pre + textwrap.dedent(code)], cwd=WORK["cwd"], env=env, capture_output=True,
                       text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"in {tree}: exit {p.returncode}\n{p.stderr[-3000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def run_script(tree: Path, script: str, args, timeout: int = 3600, src_edit=None):
    """Run a script of `tree` as __main__ (cwd: the scratch dir); `src_edit` rewrites its source first (the CPU
    reference)."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", WANDB_MODE="disabled",
               PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    path = tree / script
    if src_edit is None:
        cmd = [PY, str(path)] + list(args)
    else:
        boot = (f"import sys; P = {str(path)!r}; src = open(P).read()\n"
                f"for a, b, n in {src_edit!r}:\n"
                f"    assert src.count(a) == n, (a, src.count(a), n); src = src.replace(a, b)\n"
                f"sys.argv = [P] + {list(args)!r}; sys.path.insert(0, {str(path.parent)!r})\n"
                f"exec(compile(src, P, 'exec'), {{'__name__': '__main__', '__file__': P}})\n")
        cmd = [PY, "-c", boot]
    return subprocess.run(cmd, cwd=WORK["cwd"], env=env, capture_output=True, text=True, timeout=timeout)


def tree_files(t: Path) -> dict:
    out = {}
    for p in sorted(t.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and ".git" not in p.parts:
            out[str(p.relative_to(t))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


# ------------------------------------------------------------------------------------------------ Q1 the tree
def q1(a):
    c15t, t1m, t1ms = tree_files(a.tree), tree_files(T1M), tree_files(T1MS)
    extra = sorted(set(c15t) - set(t1m))
    missing = sorted(set(t1m) - set(c15t))
    changed = sorted(f for f in set(c15t) & set(t1m) if c15t[f] != t1m[f])
    blob = subprocess.run(["git", "-C", str(REPO), "show", f"{a.commit}:{NEW}"], capture_output=True).stdout
    blob_ok = bool(blob) and hashlib.sha256(blob).hexdigest() == c15t.get(NEW)
    ok = extra == [NEW] and not missing and not changed and blob_ok
    report("Q1 tree", ok, f"{len(c15t)} files: code_t1m's {len(t1m)} unchanged ({len(changed)} differ, {len(missing)} "
           f"missing) plus {extra}; {NEW} equals {a.commit}'s blob: {blob_ok}")
    d = sorted(f for f in set(t1ms) | set(t1m) if t1ms.get(f) != t1m.get(f))
    report("Q1 control", len(d) > 0, f"code_t1ms against code_t1m: {len(d)} files differ (must be > 0)")


# ------------------------------------------------------------------------------------------------ Q2 the models
BUILD = """
import hashlib, json, torch
from eo.finetune.init import build_finetuned
model, cfg = build_finetuned({cfg!r}, {ck!r}, device="cpu", overrides=[{init!r}] + {ov!r})
h = hashlib.sha256(); n = 0
for k, v in sorted(model.state_dict().items()):
    t = v.detach().cpu().contiguous().reshape(-1)
    h.update(k.encode()); h.update(str(v.dtype).encode()); h.update(str(tuple(v.shape)).encode())
    h.update(t.view(torch.uint8).numpy().tobytes()); n += 1
print(json.dumps({{"sha": h.hexdigest(), "tensors": n, "vocab": int(model.config.vocab_size),
                  "regime": str(cfg.finetune.regime)}}))
"""


def build_sha(tree, cfg, ckp, init, ov):
    return run_in(tree, BUILD.format(cfg=cfg, ck=ckp, init=f"finetune.init_from={init}", ov=list(ov)))


def q2(a):
    pairs = [(f"S {t} s42", T1MS, CFG[t], ck(S_RUN[t]), MAPBASE, [f"model_config.vocab_size={V}"]) for t in CFG]
    pairs += [("S BEN s42 (both rows' save)", A4BO3, "eo_ben/benv2_opt_d8", ck(S_BEN), BENBASE, [f"ben.root={BENROOT}"]),
              ("S BEN s45 (row S2's save)", A4BO3, "eo_ben/benv2_opt_d8", ck(S_BEN_S45), BENBASE,
               [f"ben.root={BENROOT}"]),
              ("M1' s43", T1M, "eo_seg/s70j3_c12_b4375", ck(M_S43), MSTART, FULL)]
    got = {}
    for name, own, cfg, ckp, init, ov in pairs:
        x, y = build_sha(own, cfg, ckp, init, ov), build_sha(a.tree, cfg, ckp, init, ov)
        got[name] = y
        report(f"Q2 {name}", x == y, f"{own.parent.name}: {x['sha'][:16]} ({x['tensors']} tensors, {x['vocab']} ids, "
               f"{x['regime']}); code_c15t: {y['sha'][:16]}")
    z = build_sha(a.tree, CFG["pastis"], ck(S_P7_S43), MAPBASE, [f"model_config.vocab_size={V}"])
    report("Q2 control", z["sha"] != got["S pastis s42"]["sha"],
           f"S pastis s43 ({S_P7_S43[1]}) {z['sha'][:16]} against s42's {got['S pastis s42']['sha'][:16]} (must differ)")


# ------------------------------------------------------------------------------------------------ Q3 the BEN decode
CPU_REF = [('gpu = torch.cuda.get_device_name(0)', 'gpu = "cpu"', 1), ('device="cuda"', 'device="cpu"', 1),
           ('.cuda()', '.cpu()', 3)]
KEEP = ("rows", "greedy", "marginal", "sample_freq", "slot_mass")


def q3(a, tmp: Path):
    cases = [("S BEN s42", ck(S_BEN), BENBASE, [f"ben.root={BENROOT}"]),
             ("M1' s43", ck(M_S43), MSTART, [f"ben.root={BENROOT}"] + FULL)]
    for name, ckp, init, ov in cases:
        ovs = sum((["--override", o] for o in ov), [])
        common = ["--config", "eo_ben/benv2_opt_d8", "--checkpoint", ckp, "--tag", "q3", "--conditions", "S2",
                  "--k", "4", "--batch", "3", "--autocast", "none", "--init-from", str(init), "--limit", "6"] + ovs
        outa, outb, outc = tmp / f"q3a_{name[:1]}", tmp / f"q3b_{name[:1]}", tmp / f"q3c_{name[:1]}"
        pa = run_script(a.tree, NEW, common + ["--role", "val", "--device", "cpu", "--out-root", str(outa)])
        pb = run_script(a.tree, "eo/experiments/bigearthnet/benv2_opt_decode.py",
                        ["views"] + common + ["--views", "0", "--subdir", "k4", "--out-root", str(outb)],
                        src_edit=CPU_REF)
        pc = run_script(a.tree, NEW, common + ["--role", "val", "--device", "cpu", "--seed", "1",
                                               "--out-root", str(outc)])
        if pa.returncode or pb.returncode or pc.returncode:
            report(f"Q3 {name}", False, f"exit {pa.returncode}/{pb.returncode}/{pc.returncode}: "
                   f"{(pa.stderr or pb.stderr or pc.stderr)[-1500:]}")
            continue
        ck_name = Path(ckp).name
        za = np.load(outa / "q3" / ck_name / "val_k4" / "S2.npz")
        zb = np.load(outb / "q3" / ck_name / "k4" / "S2.npz")
        zc = np.load(outc / "q3" / ck_name / "val_k4" / "S2.npz")
        ja = json.loads((outa / "q3" / ck_name / "val_k4" / "S2.json").read_text())
        same = {k: bool(np.array_equal(za[k], zb[k]) and za[k].dtype == zb[k].dtype) for k in KEEP}
        keys_ok = sorted(za.files) == sorted(KEEP) and "truth" in zb.files
        score_free = not any(s in k.lower() for k in ja for s in ("f1", "map", "truth", "score", "ap"))
        report(f"Q3 {name}", all(same.values()) and keys_ok and score_free,
               f"against benv2_opt_decode views at view 0 (CPU, same tree): {same}; npz keys {sorted(za.files)}; "
               f"JSON score-free {score_free}; {ja['n']} rows, K {ja['k']}, {ja['vocab_size']} ids")
        report(f"Q3 control {name}", not np.array_equal(za["marginal"], zc["marginal"]),
               "the script at --seed 1: marginal differs from --seed 0's (must differ)")


# ------------------------------------------------------------------------------------------------ Q4 BEN's test role
BEN_TEST = """
import json, numpy as np, torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict
from util.config import preprocess_config
from eo.data.ben_dataset import from_config, load_index
from eo.data import ben_vocab_nc
with initialize_config_dir(config_dir={conf!r}, version_base=None):
    cfg = compose(config_name="eo_ben/benv2_opt_d8", overrides={ov!r})
with open_dict(cfg):
    cfg.wandb = False; cfg.tensorboard = False; cfg.num_train_steps = 1; cfg.stop_steps = 1
cfg = preprocess_config(cfg)
ds = from_config(cfg, "test", condition="S1S2", gen_s2=None, prompts_only=True)
idx = ds.index_frame
want = np.flatnonzero(idx["test"].to_numpy(bool))
res = {{"n": int(len(ds)), "rows_equal": bool(np.array_equal(ds.rows, want)),
       "labels_all_minus1": bool((ds.labels19[ds.rows] == -1).all())}}
try:
    ds.classes(int(ds.rows[0])); res["classes_refused"] = False
except RuntimeError:
    res["classes_refused"] = True
bad = 0
for p in np.linspace(0, len(ds) - 1, 8).astype(int):
    row = int(ds.rows[p]); pr = ds.prompt(int(p), "S1S2", view=0)
    if int(pr[-1]) != ds.V.BO_BEN: bad += 1
    for src in ("S2", "S1"):
        info = ds.V.get_modality(ds.V.INPUT_MODALITIES[src])
        body = torch.from_numpy(np.asarray(ds._arrays()[src][row], dtype=np.int64)) + info.codebook_offset
        hit = any(torch.equal(pr[i + 1:i + 1 + len(body)], body) and int(pr[i]) == info.bo_id
                  for i in range(len(pr) - len(body)))
        bad += 0 if hit else 1
res["prompt_mismatches"] = bad
try:
    from_config(cfg, "test", condition="S2", gen_s2=None); res["control_refused"] = False
except ValueError:
    res["control_refused"] = True
print(json.dumps(res))
"""


def q4(a, tmp: Path):
    r = run_in(a.tree, BEN_TEST.format(conf=str(a.tree / "conf/pretrain_vision"), ov=[f"ben.root={BENROOT}"] + FULL))
    ok = r["n"] == 4000 and r["rows_equal"] and r["labels_all_minus1"] and r["classes_refused"] \
        and r["prompt_mismatches"] == 0
    report("Q4 dataset", ok, f"{r}")
    report("Q4 control dataset", r["control_refused"], "the test role without prompts_only is refused (must be)")
    out = tmp / "q4"
    args = ["--config", "eo_ben/benv2_opt_d8", "--checkpoint", ck(M_S43), "--tag", "q4", "--conditions", "S2,S1S2",
            "--k", "2", "--batch", "2", "--autocast", "none", "--init-from", str(MSTART), "--limit", "4",
            "--device", "cpu", "--out-root", str(out), "--override", f"ben.root={BENROOT}"] \
        + sum((["--override", o] for o in FULL), [])
    p = run_script(a.tree, NEW, args)
    ok = p.returncode == 0
    det = f"exit {p.returncode}"
    if ok:
        split = __import__("pandas").read_parquet(BENROOT / "index.parquet")["split"].astype(str).to_numpy()
        test_rows = set(np.flatnonzero(split == "test").tolist())      # as eo/data/ben_dataset.load_index
        for c in ("S2", "S1S2"):
            z = np.load(out / "q4" / M_S43[1] / "test_k2" / f"{c}.npz")
            j = json.loads((out / "q4" / M_S43[1] / "test_k2" / f"{c}.json").read_text())
            good = sorted(z.files) == sorted(KEEP) and set(z["rows"].tolist()) <= test_rows and len(z["rows"]) == 4 \
                and z["marginal"].shape == (4, 19) and j["role"] == "test"
            ok &= good
            det += f"; {c}: rows {z['rows'].tolist()} in test {good}, keys {sorted(z.files)}"
    else:
        det += p.stderr[-1500:]
    report("Q4 decode", ok, det)
    p2 = run_script(a.tree, NEW, args[:-2] + ["--role", "train"])
    report("Q4 control script", p2.returncode != 0 and "invalid choice" in p2.stderr,
           f"--role train: exit {p2.returncode} (must refuse)")


# ------------------------------------------------------------------------------------------------ Q5 the maps' test role
SEG_TEST = """
import json, numpy as np, torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict
from util.config import preprocess_config
from eo.data import seg_dataset as SD
res = {{}}
for task, name in {cfgs!r}.items():
    with initialize_config_dir(config_dir={conf!r}, version_base=None):
        cfg = compose(config_name=name, overrides=["seg.root={root}", "seg.eval_split=test"] + {full!r})
    with open_dict(cfg):
        cfg.wandb = False; cfg.tensorboard = False; cfg.num_train_steps = 1; cfg.stop_steps = 1
    cfg = preprocess_config(cfg)
    spec = SD.spec_from_cfg(cfg, "eval"); spec.variant = "full"
    try:
        SD.SegDataset(spec, max_length=None, seed=42); refused = False
    except PermissionError:
        refused = True
    spec = SD.spec_from_cfg(cfg, "eval"); spec.variant = "full"
    ds = SD.SegDataset(spec, max_length=None, seed=42, allow_test=True)
    import pandas as pd
    vroot = pd.read_parquet("{root}/" + task + "/tok/views.parquet")
    views = ds.views.view.values
    same_views = bool(np.array_equal(views, vroot.view.values) and (vroot.split == "test").all())
    probe = np.linspace(0, len(views) - 1, 8).astype(int)
    shape, dtype = ds.maps.shape, ds.maps.dtype          # the test maps' header only: their values are never read
    got = []
    for seed in (1, 2):                                  # two random contents in place of the test maps
        ds.maps = np.random.default_rng(seed).integers(0, ds.map_size, size=shape).astype(dtype)
        got.append(([ds.prompt(int(views[i])) for i in probe], [ds.sequence(int(views[i]))["input_ids"] for i in probe]))
    (p0, s0), (p1, s1) = got
    res[task] = {{"split": spec.split, "n_views": int(len(views)), "same_views_as_root": same_views,
                 "prompts_unchanged": all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(p0, p1)),
                 "sequences_changed": all(not torch.equal(a, b) for a, b in zip(s0, s1)),
                 "n_probed": int(len(probe)),
                 "refused_without_allow_test": refused}}
print(json.dumps(res))
"""


def scrambled_root(tmp: Path, task: str, seed: int) -> Path:
    """A copy of T1's test root for `task`: every file a symlink to the original, but MAP_b4375_224/tokens.npy, which
    holds random codes of its shape and dtype (the test maps' header is read; their values never are)."""
    dst = tmp / f"scr{seed}" / task / "tok"
    src = TESTROOT / task / "tok"
    for p in src.rglob("*"):
        q = dst / p.relative_to(src)
        if p.is_dir():
            q.mkdir(parents=True, exist_ok=True)
        elif p.name == "tokens.npy" and p.parent.name == "MAP_b4375_224":
            q.parent.mkdir(parents=True, exist_ok=True)
            m = np.load(p, mmap_mode="r")
            n_codes = int(json.loads((p.parent / "metadata.json").read_text())["frozen"]["n_codes"])
            np.save(q, np.random.default_rng(seed).integers(0, n_codes, size=m.shape).astype(m.dtype))
        else:
            q.parent.mkdir(parents=True, exist_ok=True)
            q.symlink_to(p)
    return tmp / f"scr{seed}"


def q5(a, tmp: Path):
    r = run_in(a.tree, SEG_TEST.format(cfgs=CFG, conf=str(a.tree / "conf/pretrain_vision"), root=str(TESTROOT),
                                       full=FULL))
    for t in CFG:
        x = r[t]
        report(f"Q5 dataset {t}", x["split"] == "test" and x["n_views"] == NVIEWS[t] and x["same_views_as_root"]
               and x["prompts_unchanged"], f"{x}")
        report(f"Q5 control {t}", x["refused_without_allow_test"] and x["sequences_changed"],
               "without allow_test the split is refused, and the scramble reaches the full sequence (both must hold)")
    outs = {}
    for name, root in (("random maps 1", scrambled_root(tmp, "cloudsen12", 1)),
                       ("random maps 2", scrambled_root(tmp, "cloudsen12", 2))):
        out = tmp / f"q5_{name}"
        p = run_script(a.tree, "eo/scripts/eval_seg.py",
                       ["generate", "--config", CFG["cloudsen12"], "--override", f"seg.root={root}",
                        "--override", "seg.eval_split=test", "--allow-test"] + sum((["--override", o] for o in FULL), [])
                       + ["--init-from", str(MSTART), "--precision", "fp32", "--batch", "2", "--checkpoint", ck(M_S43),
                          "--variant", "full", "--k", "1", "--temperature", "1.0", "--seed", "0", "--limit", "2",
                          "--out", str(out)])
        if p.returncode:
            report("Q5 generate", False, f"{name}: exit {p.returncode}: {p.stderr[-1500:]}")
            return
        outs[name] = out
    ca, cb = np.load(outs["random maps 1"] / "codes.npy"), np.load(outs["random maps 2"] / "codes.npy")
    ra = json.loads((outs["random maps 1"] / "record.json").read_text())
    report("Q5 generate", np.array_equal(ca, cb) and ra["split"] == "test" and ra["allow_test"] is True
           and ra["views"] == [0, 1], f"CloudSen12, M1' s43, 2 views x K 1 on the CPU: codes {ca.shape} equal under "
           f"two random contents of the test maps: {bool(np.array_equal(ca, cb))}; record split {ra['split']}, "
           f"views {ra['views']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="Q1,Q2,Q3,Q4,Q5")
    ap.add_argument("--tree", type=Path, default=C15T)
    ap.add_argument("--commit", default="HEAD", help="the fork commit whose c15t_ben_test.py the tree must hold")
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        sys.exit("run with CUDA_VISIBLE_DEVICES= (CPU only)")
    only = set(a.only.split(","))
    with tempfile.TemporaryDirectory(prefix="verify_c15t_", dir="/data/enric/tmp") as td:
        tmp = Path(td)
        WORK["cwd"] = str(tmp)
        for q, f in (("Q1", q1), ("Q2", q2), ("Q3", q3), ("Q4", q4), ("Q5", q5)):
            if q in only:
                f(a) if q in ("Q1", "Q2") else f(a, tmp)
    n_ok = sum(ok for _, ok in RESULTS)
    print(f"\n{n_ok}/{len(RESULTS)} pass" + ("" if n_ok == len(RESULTS) else
                                             f"; FAILED: {[n for n, ok in RESULTS if not ok]}"))
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
