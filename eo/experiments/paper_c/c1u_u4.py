"""Paper C Thread 1, C1.U's U4 (docs/plans/paper_c_thread1.md, C1.U): M0-U, M1'-U and M1'-U-K, C1.2's M0 and C1.3's M1'
and M1'-K on the U chain, with LULC and the task maps sharing LULC's trained rows. `.venv`, CPU.

The design's `map_cu` (task map code c at LULC's id) is realised up to a permutation of the table's rows, as U3 did for
the S reruns, so that no layout, map, BEN or decode code changes:
  * the start: U2's checkpoint-20720 (the M arms start from N6's 20720) extended to map_c exactly as N6's 20720 was, then
    LULC's slot [76,800, 81,175) and the map slot [81,296, 85,671) exchanged in the tied table (c1u_u3.py swap):
    /data/enric/runs/pretrain/paper_c_u/base/c1u_n6u_ext_map_cu_ckpt20720. Map code c sits on LULC's trained row c;
  * the data: thread1.replay.lulc_rows: map (eo/data/thread1_mix.py) moves the replay's LULC ids by +4,496 onto the map
    slot, in training and in the five temporal eval sets. The task maps are map_c's, so LULC's code c and map code c
    are one id and one row;
  * the configs: eo_thread1/m1u, m0u, m1ku (m1, m0 and m1k on the U chain), with C1.3's R overrides on the command line;
  * the reads: decodes (BEN, the maps) read the trained model as it is (map_c's tools). The forgetting and time reads
    run A1's tools on the lulcmap val root, whose LULC ids are LULC's own: `unswap` exchanges the trained table's two
    slots back first, which is that same model with its rows permuted.

    unswap --ckpt DIR --out DIR      a trained checkpoint's weights with the two slots exchanged back (config and
                                     generation config copied; unswap.json records both hashes)
    check [--only U1,...] [--out F]  the CPU gate, U1-U8, each with a control that must fail

Gate:
  U1 the edit changes no existing arm: thread1_mix.plan's data settings and schedule (codes and ordinals) of m0, m1,
     m1k, m1 and m1k under C1.3's R overrides, m1_cpu_smoke, H-full and its CPU smoke, and MoR's eo_mor_mx arms (all 11),
     and MM-5B's specialist config as thread1_mix.compose resolves it, equal, by SHA-256, HEAD's code's from a
     `git archive` (control: m1u's, which record lulc_rows);
  U2 the configs: m1u differs from m1 in exactly the four keys its header names, m0u from m1u in thread1.train_tasks,
     m1ku from m1u in thread1.as_replay (control: m0u against m1 differs in more);
  U3 the replay: m1u's (under R) single and four-date micro-batches equal U2's arm's (eo_terramesh/arm_b10cltrxncut_
     vanilla) at the same (seed, draw epoch, index), with LULC's ids moved by +4,496 and every other key and id equal;
     the record names U2's (control: the same micro-batch unmoved, and the next epoch's);
  U4 ids: no task micro-batch of m1u (under R) holds an id in LULC's slot; no moved replay micro-batch holds one either
     (control: the unmoved replay does);
  U5 the stream classifier reads every moved replay micro-batch as its kind (control: a planted BO_MAP reads as a task);
  U6 the eval sets: m1u's five temporal sets are U2's arm's moved, and its four task sets are m1's (control: unmoved);
  U7 the start and preflight: the start is the pre-swap table exchanged (c1u_u3 S1); preflight's pretrain_init and
     thread1 data checks pass on m1u, m0u and m1ku under R (controls: lulc_rows "lulc" refused; the swapped weights
     under the pre-swap record refused);
  U8 unswap: unswap(start) is the pre-swap start bit for bit; on U2's temporal val micro-batches with LULC, the swapped
     start's logits on the moved ids equal the pre-swap start's on the original ids, columns exchanged, within 1e-4
     (control: the swapped start on the unmoved ids differs by more than 0.1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c1u_u3 as U3  # noqa: E402  (slots, perm, sha256, s1_rows)

GIT_REPO = Path(os.environ.get("C1U_GIT_REPO", str(REPO)))   # HEAD for U1 (a private copy of the code names the checkout)
BASE = Path("/data/enric/runs/pretrain/paper_c_u/base")
START = BASE / "c1u_n6u_ext_map_cu_ckpt20720"
PRE = BASE / "c1u_n6u_ext_map_c_ckpt20720_preswap"
U2_RUN = Path("/data/enric/runs/pretrain/paper_c_u/c1u_u2_20261212_1628")
U2_ARM = "eo_terramesh/arm_b10cltrxncut_vanilla"
TRAIN_ROOT = "/data/enric/data/TerraMesh/train_root"
LULCMAP_TRAIN_ROOT = "/data/enric/data/TerraMesh/train_root_lulcmap"   # U's arms (token set clean_lulcmap) read this one
R_OVR = ["thread1.task_slots=6", "thread1.updates=3067", "num_train_steps=3067", "stop_steps=3067",
         "num_warmup_steps=153", "lr_scheduler_kwargs.num_decay_steps=583", "save_steps=207", "eval_steps=207"]
U_KEYS = {"multimodal.token_set", "thread1.replay.record", "thread1.replay.lulc_rows", "pretrain_init.conversion"}
EXISTING = [("eo_thread1/m0", []), ("eo_thread1/m1", []), ("eo_thread1/m1k", []), ("eo_thread1/m1", R_OVR),
            ("eo_thread1/m1k", R_OVR), ("eo_thread1/m1_cpu_smoke", []), ("eo_consistency/hfull", []),
            ("eo_consistency/hfull_cpu_smoke", [])] + [
            (f"eo_mor_mx/{n}", []) for n in ("a_mx", "a_mx_s43", "a_mx_upd", "k_mx", "k_mx_s43", "kr_mx", "r_mx", "r_mx_s43",
                                             "u2_mx", "v5_mx", "mx_cpu_smoke")]   # widened 14 Dec (orchestrator, c-one-model)
COMPOSED = ["eo_seg/mm5b_s"]   # MM-5B's specialist: composed through thread1_mix.compose only, so its resolved config
RESULTS: list = []


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


def env_setup() -> None:
    from util.env import load_dotenv
    load_dotenv()
    os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", TRAIN_ROOT)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def _flat(d, at=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{at}{k}."))
        else:
            out[f"{at}{k}"] = v
    return out


def compose(name: str, overrides=()):
    from eo.data import thread1_mix as TM
    return TM.compose(name, list(overrides))


# ------------------------------------------------------------------------------------------------------------ unswap
def cmd_unswap(a) -> int:
    import torch
    from safetensors.torch import load_file, save_file
    src, out = Path(a.ckpt), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    cfg = json.loads((src / "config.json").read_text())
    if int(cfg["vocab_size"]) != 85680:
        raise SystemExit(f"{src}: {cfg['vocab_size']} ids, not map_c's 85,680")
    t = load_file(str(src / "model.safetensors"))
    p = U3.perm(int(cfg["vocab_size"]))
    t[U3.EMB] = t[U3.EMB][p].contiguous()
    if "lm_head.weight" in t:
        raise SystemExit("an untied lm_head: unswap expects the tied table")
    tmp = out.parent / f".incoming_{out.name}"
    tmp.mkdir(parents=True)
    save_file(t, str(tmp / "model.safetensors"), metadata={"format": "pt"})
    for f in ("config.json", "generation_config.json"):
        if (src / f).exists():
            shutil.copy2(src / f, tmp / f)
    (lu, mp, n) = U3.slots()
    (tmp / "unswap.json").write_text(json.dumps({
        "what": "C1.U U4: a trained U checkpoint (map_c ids, the task maps and LULC on the map slot) with LULC's slot and "
                "the map slot exchanged back, so LULC's ids are its own (the lulcmap roots'); the same model up to a "
                "permutation of the tied table's rows", "source": str(src),
        "source_weights_sha256": U3.sha256(src / "model.safetensors"), "weights_sha256": U3.sha256(tmp / "model.safetensors"),
        "lulc_slot": list(lu), "map_slot": list(mp), "n_rows": n, "fork_commit": _head()}, indent=1) + "\n")
    tmp.rename(out)
    print(f"wrote {out}")
    del torch
    return 0


def _head() -> str:
    return subprocess.run(["git", "-C", str(GIT_REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------------------------------------------------ checks
SETTINGS_SNIPPET = r"""
import hashlib, json, os, sys
repo = sys.argv[1]; sys.path.insert(0, repo); os.chdir(repo)
from util.env import load_dotenv; load_dotenv()
os.environ.setdefault("TERRAMESH_TRAIN_TOK_ROOT", "%s"); os.environ["CUDA_VISIBLE_DEVICES"] = ""
from eo.data import thread1_mix as TM
from omegaconf import OmegaConf
out = {}
for name, ov in json.loads(sys.argv[2]):
    p = TM.plan(TM.compose(name, ov))
    h = hashlib.sha256(json.dumps(p.settings, sort_keys=True).encode())
    h.update(p.schedule.codes.tobytes()); h.update(p.schedule.ordinals.tobytes())
    out[name + " " + " ".join(ov)] = h.hexdigest()
for name in json.loads(sys.argv[3]):
    c = OmegaConf.to_container(TM.compose(name, []), resolve=False)
    out[name + " (composed)"] = hashlib.sha256(json.dumps(c, sort_keys=True, default=str).encode()).hexdigest()
print("SETTINGS " + json.dumps(out))
""" % TRAIN_ROOT


def _settings_in(repo: Path, arms) -> dict:
    r = subprocess.run([sys.executable, "-c", SETTINGS_SNIPPET, str(repo), json.dumps(arms), json.dumps(COMPOSED)], capture_output=True,
                       text=True, cwd=str(repo), env={**os.environ, "PYTHONPATH": str(repo)})
    line = [x for x in r.stdout.splitlines() if x.startswith("SETTINGS ")]
    if r.returncode != 0 or not line:
        raise RuntimeError(f"settings in {repo} failed: {r.stderr[-800:]}")
    return json.loads(line[0][9:])


def u1() -> None:
    with tempfile.TemporaryDirectory(dir="/data/enric/tmp") as td:
        head = Path(td) / "head"
        head.mkdir()
        subprocess.run(f"git -C {GIT_REPO} archive HEAD | tar -x -C {head}", shell=True, check=True)
        shutil.copy2(REPO / ".env", head / ".env")
        old = _settings_in(head, EXISTING)
    new = _settings_in(REPO, EXISTING + [("eo_thread1/m1u", R_OVR)])
    same = {k: old[k] == new[k] for k in old}
    record("U1 the edit changes no existing arm's data settings and schedule (and MM-5B's specialist config)",
           all(same.values()) and len(same) == len(EXISTING) + len(COMPOSED),
           "; ".join(f"{k.split()[0]}{' +R' if 'updates=3067' in k else ''}: {'equal' if v else 'DIFFERS'} {new[k][:10]}"
                     for k, v in same.items()))
    mu = new["eo_thread1/m1u " + " ".join(R_OVR)]
    record("U1 control: m1u's settings differ from M1''s", mu != new["eo_thread1/m1 " + " ".join(R_OVR)], f"m1u {mu[:10]}")


def u2() -> None:
    from omegaconf import OmegaConf

    def flat(n):
        return _flat(OmegaConf.to_container(compose(n), resolve=False))

    def diff(a, b):
        fa, fb = flat(a), flat(b)
        return {k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}
    d1, d0, dk = diff("eo_thread1/m1", "eo_thread1/m1u"), diff("eo_thread1/m1u", "eo_thread1/m0u"), \
        diff("eo_thread1/m1u", "eo_thread1/m1ku")
    record("U2 the U configs differ from M's in exactly their keys",
           d1 == U_KEYS and d0 == {"thread1.train_tasks"} and dk == {"thread1.as_replay"},
           f"m1->m1u {sorted(d1)}; m1u->m0u {sorted(d0)}; m1u->m1ku {sorted(dk)}")
    c = diff("eo_thread1/m1", "eo_thread1/m0u")
    record("U2 control: m0u against m1 differs in more than one key", len(c) > 1, f"{sorted(c)}")


_CACHE: dict = {}


def mixture():
    from eo.data import thread1_mix as TM
    if "mix" not in _CACHE:
        _CACHE["mix"] = TM.build_train(compose("eo_thread1/m1u", R_OVR))
    return _CACHE["mix"]


def u2_ref():
    from eo.data import temporal_dataset as TD
    from lm_dataset.load_dataset import MULTIMODAL_DATASETS
    if "ref" not in _CACHE:
        n = compose(U2_ARM)
        _CACHE["ref"] = (n, TD.build_train(n, MULTIMODAL_DATASETS["terramesh_temporal"]["root_dir"]))
    return _CACHE["ref"]


def _index_of(ds, stream: str, q: int) -> int:
    import numpy as np
    from eo.data import thread1_mix as TM
    at = np.flatnonzero((ds.schedule.codes == TM.ALL_STREAMS.index(stream)) & (ds.schedule.ordinals == int(q)))
    if len(at) != 1:
        raise RuntimeError(f"{stream} {q}: {len(at)} indices")
    return int(at[0])


class lulcmap_train_root:
    """TERRAMESH_TRAIN_TOK_ROOT names the lulcmap train root inside the block (U's arms and U2's), the original after."""

    def __enter__(self):
        self.old = os.environ.get("TERRAMESH_TRAIN_TOK_ROOT")
        os.environ["TERRAMESH_TRAIN_TOK_ROOT"] = LULCMAP_TRAIN_ROOT

    def __exit__(self, *a):
        if self.old is None:
            os.environ.pop("TERRAMESH_TRAIN_TOK_ROOT", None)
        else:
            os.environ["TERRAMESH_TRAIN_TOK_ROOT"] = self.old


def u3_u4_u5() -> None:
    with lulcmap_train_root():
        _u3_u4_u5()


def _u3_u4_u5() -> None:
    import numpy as np
    import torch
    from eo.data import temporal_dataset as TD
    from eo.data import thread1_mix as TM
    from eo.train.stream_losses import StreamClassifier
    ds = mixture()
    n2, ref = u2_ref()
    rm = TM.LulcRowsToMap()
    lo, hi = rm.lo, rm.lo + rm.n
    rec = json.loads((U2_RUN / TD.DATA_RECORD).read_text())
    changes = TD.data_record_changes(rec, TD.data_settings(n2))
    named = ds.data_settings["thread1"]["replay"]
    sc = StreamClassifier(85680)
    first = int(ds.tc.first_epoch)
    bad, n, moved, other_same, unmoved_same, lulc_left, cls_bad, seen = [], 0, 0, 0, 0, 0, [], set()
    for kind in TM.REPLAY:
        per = int(ref.n_single if kind == "single" else ref.n_temporal)
        total = int(ds.schedule.totals[kind])
        for q in sorted({0, 1, per - 1, per, total - 1}):
            e_want = first + q // per
            a = ref.assignment(e_want)
            i_want = int((np.flatnonzero(a < 0) if kind == "single" else np.flatnonzero(a >= 0))[q % per])
            i = _index_of(ds, kind, q)
            (e, k), = ds.describe(i)["members"]
            got = ds[i]
            ref.set_draw_epoch(e_want)
            raw = ref[i_want]
            want = rm(raw)
            if (e, k) != (e_want, i_want) or not all(torch.equal(got[x], want[x]) for x in TM.KEYS):
                bad.append((kind, q))
            m = ((raw["input_ids"] >= lo) & (raw["input_ids"] < hi)).sum().item()
            moved += m
            unmoved_same += m > 0 and torch.equal(got["input_ids"], raw["input_ids"])
            lulc_left += int(((got["input_ids"] >= lo) & (got["input_ids"] < hi)).sum().item())
            if sc.classify(got["input_ids"]) != kind:
                cls_bad.append((kind, q))
            ref.set_draw_epoch(e_want + 1)
            other_same += all(torch.equal(got[x], rm(ref[i_want])[x]) for x in TM.KEYS)
            n += 1
            seen.add((kind, e_want))
    record("U3 the replay is U2's, LULC's ids moved onto the map slot",
           not bad and not changes and moved > 0 and named.get("lulc_rows") == "map"
           and Path(str(named.get("record"))).parent.name == U2_RUN.name,
           f"{n} micro-batches equal U2's arm's at the same (seed, epoch, index) after the move; {moved} LULC tokens moved "
           f"by +{rm.shift}; U2's record vs the arm: {len(changes)} changes; the run records {named}; off {bad[:2]}")
    record("U3 control: unmoved, and the next epoch", unmoved_same == 0 and other_same == 0,
           f"unmoved equal {unmoved_same}; next epoch equal {other_same} of {n}")
    # U4: task micro-batches hold no LULC id; the moved replay holds none
    task_lulc, nt = 0, 0
    for s in ("ben1", "ben2", "pastis", "cloudsen12", "kurosiwo"):
        tot = int(ds.schedule.totals.get(s, 0))
        for q in sorted({0, 1, tot // 2, tot - 1}):
            b = ds[_index_of(ds, s, q)]
            task_lulc += int(((b["input_ids"] >= lo) & (b["input_ids"] < hi)).sum().item())
            if sc.classify(b["input_ids"]) == ("ben" if s.startswith("ben") else s):
                nt += 1
            else:
                cls_bad.append((s, q))
    record("U4 no task micro-batch, and no moved replay micro-batch, holds a LULC id", task_lulc == 0 and lulc_left == 0,
           f"{nt} task micro-batches (BEN 1/2, three maps): {task_lulc} LULC ids; {n} moved replay: {lulc_left}")
    record("U4 control: the unmoved replay holds LULC ids", moved > 0, f"{moved}")
    record("U5 the stream classifier reads every moved micro-batch as its stream", not cls_bad, f"off {cls_bad[:3]}")
    from eo.data import map_vocab as MV
    b = dict(ds[_index_of(ds, "single", 0)])
    ids = b["input_ids"].clone()
    ids[0, 1] = MV.LAYOUT_C.bo("pastis")
    record("U5 control: a planted BO_MAP reads as a task", sc.classify(ids) in ("pastis", "mixed"), sc.classify(ids))


def u6() -> None:
    import torch
    from eo.data import thread1_mix as TM
    from lm_dataset.load_dataset import _build_temporal
    ev = TM.build_eval(compose("eo_thread1/m1u", R_OVR))
    ref = dict(_build_temporal(compose(U2_ARM), want="eval"))
    m1 = TM.build_eval(compose("eo_thread1/m1", R_OVR))
    rm = TM.LulcRowsToMap()
    bad, n, moved, same_unmoved = [], 0, 0, 0
    for k, r in ref.items():
        for j in sorted({0, len(r) - 1}):
            g, raw = ev[k][j], r[j]
            if not all(torch.equal(g[x], rm(raw)[x]) for x in TM.KEYS):
                bad.append((k, j))
            mm = ((raw["input_ids"] >= rm.lo) & (raw["input_ids"] < rm.lo + rm.n)).sum().item()
            moved += mm
            same_unmoved += mm > 0 and torch.equal(g["input_ids"], raw["input_ids"])
            n += 1
    tb = []
    for k in ("ben", "pastis", "cloudsen12", "kurosiwo"):
        for j in (0, len(m1[k]) - 1):
            if not all(torch.equal(ev[k][j][x], m1[k][j][x]) for x in TM.KEYS):
                tb.append((k, j))
    record("U6 the eval sets: the temporal ones U2's arm's moved, the task ones M1's",
           not bad and not tb and sorted(ev) == sorted(m1) and moved > 0,
           f"{n} temporal micro-batches over {sorted(ref)} ({moved} LULC tokens moved); task sets equal M1's: {not tb}; "
           f"off {bad[:2]} {tb[:2]}")
    record("U6 control: the unmoved temporal eval differs", same_unmoved == 0, f"{same_unmoved} equal unmoved")


def u7() -> None:
    from eo.train import preflight as PF
    n0 = len(U3.RESULTS)
    U3.s1_rows(PRE, START)
    for r in U3.RESULTS[n0:]:
        record("U7 " + r["check"], r["pass"], r["detail"])

    def pf(config: str, extra=None, conv=None, r=True):
        ov = {k.split("=")[0]: k.split("=", 1)[1] for k in R_OVR} if r else {}
        if conv is not None:
            ov["pretrain_init.conversion"] = str(conv)
        ov.update(extra or {})
        ctx = PF.PreflightContext(gpu_alias="titanx", run_dir=Path("/data/enric/tmp/none"),
                                  config_path=REPO / "conf/pretrain_vision" / f"{config}.yaml", check_torch=False,
                                  overrides=ov, env={**os.environ, "TERRAMESH_TRAIN_TOK_ROOT": LULCMAP_TRAIN_ROOT})
        with lulcmap_train_root():
            return PF.check_pretrain_init(ctx), PF.check_thread1_data(ctx)
    res = {}
    for arm in ("m1u", "m0u", "m1ku"):               # as the arm job runs them: M0-U as C1.2's M0, the others under R
        res[arm] = pf(f"eo_thread1/{arm}", None, START, r=arm != "m0u")
    record("U7 preflight's pretrain_init and thread1 data checks pass on m1u and m1ku under R, m0u as M0",
           all(a.ok and b.ok for a, b in res.values()),
           "; ".join(f"{k}: {a.ok}/{b.ok} {a.detail[:50]} | {b.detail[:70]}" for k, (a, b) in res.items()))
    c1 = pf("eo_thread1/m1u", {"thread1.replay.lulc_rows": "lulc"}, START)[1]
    record("U7 control: lulc_rows 'lulc' refused", not c1.ok, c1.detail[:120])
    with tempfile.TemporaryDirectory(dir="/data/enric/tmp") as td:
        t = Path(td) / "c1u_n6u_ext_map_cu_ckpt20720"
        t.mkdir()
        for f in ("config.json", "generation_config.json", "model.safetensors"):
            os.symlink(START / f, t / f)
        shutil.copy2(PRE / "extension.json", t / "extension.json")
        c2 = pf("eo_thread1/m1u", None, t)[0]
    record("U7 control: the swapped weights under the pre-swap record refused", not c2.ok, c2.detail[:120])


def u8() -> None:
    import torch
    from safetensors.torch import load_file
    from eo.data import thread1_mix as TM
    from lm_dataset.load_dataset import _build_temporal
    with tempfile.TemporaryDirectory(dir="/data/enric/tmp") as td:
        out = Path(td) / "unswapped"

        class A:
            ckpt, out = str(START), None
        A.out = str(out)
        cmd_unswap(A)
        a, b = load_file(str(out / "model.safetensors")), load_file(str(PRE / "model.safetensors"))
        exact = sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) for k in a)
        record("U8 unswap(start) is the pre-swap start, bit for bit", exact, f"{len(a)} tensors")
    del a, b
    ref = dict(_build_temporal(compose(U2_ARM), want="eval"))
    rm = TM.LulcRowsToMap()
    p = U3.perm(85680)

    def model(d: Path):
        from transformers import LlamaForCausalLM
        return LlamaForCausalLM.from_pretrained(str(d), torch_dtype=torch.float32).eval()
    ms, mp = model(START), model(PRE)
    worst, ctl = 0.0, 0.0
    for k in ("temporal", "single"):
        b = ref[k][0]
        ids = b["input_ids"][:1]
        keep = int(b["attention_mask"][0].sum())
        ids, pos, am = ids[:, :keep], b["position_ids"][:1, :keep], b["attention_mask"][:1, :keep]
        has = ((ids >= rm.lo) & (ids < rm.lo + rm.n)).sum().item()
        with torch.no_grad():
            lp = mp(input_ids=ids, position_ids=pos, attention_mask=am).logits
            ls = ms(input_ids=rm({"input_ids": ids, "labels": ids})["input_ids"], position_ids=pos, attention_mask=am).logits
            lc = ms(input_ids=ids, position_ids=pos, attention_mask=am).logits
        worst = max(worst, (ls[..., p] - lp).abs().max().item())
        ctl = max(ctl, (lc[..., p] - lp).abs().max().item())
        print(f"  U8 {k}: {keep} tokens, {has} LULC", flush=True)
    record("U8 the swapped start on moved ids is the pre-swap start, columns exchanged", worst < 1e-4,
           f"max |dlogit| {worst:.2e} (tol 1e-4)")
    record("U8 control: the swapped start on unmoved ids differs", ctl > 0.1, f"{ctl:.2f}")


CHECKS = {"U1": u1, "U2": u2, "U3": u3_u4_u5, "U6": u6, "U7": u7, "U8": u8}   # U3 runs U4 and U5 too


def cmd_check(a) -> int:
    env_setup()
    only = set(a.only.split(",")) if a.only else set(CHECKS)
    t0 = time.time()
    for k, f in CHECKS.items():
        if k in only:
            try:
                f()
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                record(f"{k} raised", False, repr(e)[:300])
    ok = all(r["ok"] for r in RESULTS)
    doc = {"gate": "c1u_u4.py check", "head": _head(), "all_ok": ok, "results": RESULTS, "seconds": round(time.time() - t0)}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{sum(r['ok'] for r in RESULTS)} of {len(RESULTS)} pass{'' if ok else ': FAIL'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("unswap")
    u.add_argument("--ckpt", required=True)
    u.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--only", default=None)
    c.add_argument("--out", default=None)
    a = ap.parse_args()
    return {"unswap": cmd_unswap, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
