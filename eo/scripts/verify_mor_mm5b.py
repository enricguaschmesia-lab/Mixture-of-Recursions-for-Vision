#!/usr/bin/env python
"""Paper C's MoR thread, meeting point 5 (2026-12-22): the CPU gate of R-mm5b, the random router on the mixture cell with
MM-5B in the mix (conf/pretrain_vision/eo_mor_mx/r_mm5b.yaml, r_mm5b_s43.yaml; plan paper_c_mor_analyses.md §6.4). `.venv`,
on the CPU. Each check has a control that must fail it.

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_mor_mm5b.py [--only XM1,XM3] [--out DIR]

  XM1  The configs: r_mm5b differs from r_mx, and r_mm5b_s43 from r_mm5b, in the intended keys only; fp16, the random
       router, every save kept, 990 a save              | the same with a stray key
  XM2  The schedule at seeds 42 and 43: MM-5B's total is H-full's, its stream H-full's, member by member; each of the four
       other tasks' streams R-mx's, member by member and in order; 3,300 updates of 16; every update's task slots within
       one of each other                                 | the streams of the other seed
  XM3  The class key on MM-5B micro-batches of every written format: each position's class is the one its next token's id
       and block name, recounted here from the ids and the block's own first token
                                                        | the input frame; every map code under its row's first level
       refused: another task's token in an MM-5B row; a map code before any task token; an MM-5B micro-batch without the
       option
  XM4  Every arm of the cell keeps its key: on micro-batches of the seven streams, the key without the option equals the
       parent commit's file, and the key with it gives the same indices | the parent's key raises on an MM-5B micro-batch
  XM5  pretrain.py on the CPU, 2 updates of r_mm5b at smoke micro-batches: exit 0, finite, loss_stream_mm5b logged where the
       schedule serves it; depth_shares.jsonl names MM-5B's stream and classes, and each update's positions per (stream,
       class) equal a recount of its micro-batches       | the recount of the other update
  XM6  The data record (temporal_data.json) each run writes on lts4, built here: the same construction reproduces R42's and
       R43's files from lts4 byte for byte               | seed 42's record is not seed 43's
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

PARENT = "6fe5184"          # the commit these edits stand on
ARMS = {42: "eo_mor_mx/r_mm5b", 43: "eo_mor_mx/r_mm5b_s43"}
R_ARMS = {42: "eo_mor_mx/r_mx", 43: "eo_mor_mx/r_mx_s43"}
HFULL = "eo_consistency/hfull"
R_RECORDS = Path("/data/enric/reports/paper_c/mor_router_inputs/runs/mor-codetable/r_records")
MM5B_WS, MM5B_LTS4 = "/data/enric/data", "/mnt/lts4-students/scratch/students/guasch/mor-eo-rcp/a2_seg"
OUT = Path("/data/enric/reports/paper_c/mor_mm5b/gate")
OLD_TASKS = ("ben1", "ben2", "pastis", "cloudsen12", "kurosiwo")
RESULTS: list = []
_CACHE: dict = {}


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def _gx():
    """eo/scripts/verify_mor_mx.py, for its helpers (the .env, the smoke's overrides, the pretrain.py run)."""
    if "gx" not in _CACHE:
        spec = importlib.util.spec_from_file_location("verify_mor_mx", REPO / "eo/scripts/verify_mor_mx.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        m._env()
        _CACHE["gx"] = m
    return _CACHE["gx"]


def _plan(arm: str, overrides=()):
    from eo.data import thread1_mix as TM
    k = ("plan", arm, tuple(overrides))
    if k not in _CACHE:
        _gx()
        _CACHE[k] = TM.plan(TM.compose(arm, list(overrides)))
    return _CACHE[k]


def _train(arm: str, overrides=()):
    from eo.data import thread1_mix as TM
    k = ("train", arm, tuple(overrides))
    if k not in _CACHE:
        _gx()
        _CACHE[k] = TM.build_train(TM.compose(arm, list(overrides)))
    return _CACHE[k]


def _flat(cfg) -> dict:
    from omegaconf import OmegaConf
    out = {}

    def walk(v, p):
        if isinstance(v, dict) and v:
            for k, x in v.items():
                walk(x, f"{p}.{k}" if p else str(k))
        else:
            out[p] = v
    walk(OmegaConf.to_container(cfg, resolve=False), "")
    return out


def _diff(a, b) -> list:
    fa, fb = _flat(a), _flat(b)
    return sorted(k for k in set(fa) | set(fb) if fa.get(k, "<none>") != fb.get(k, "<none>"))


def _raises(fn, *kinds) -> bool:
    try:
        fn()
    except (kinds or (ValueError,)):
        return True
    return False


def xm1() -> None:
    from eo.data import thread1_mix as TM
    _gx()
    r, m, s = TM.compose(R_ARMS[42]), TM.compose(ARMS[42]), TM.compose(ARMS[43])
    d1, d2 = _diff(r, m), _diff(m, s)
    want1 = [f"thread1.tasks.mm5b.{k}" for k in ("config", "exposure", "overrides")]
    want2 = ["seed", "thread1.replay.record"]
    saves = set(range(int(m.save_steps), int(m.thread1.updates) + 1, int(m.save_steps)))
    facts = {"precision": str(m.precision), "rand_router": bool(m.mor.rand_router), "keep all": m.get("save_total_limit") is None,
             "990 is a save": 990 in saves, "updates": int(m.thread1.updates), "exposure": int(m.thread1.tasks.mm5b.exposure),
             "vocab": int(m.model_config.vocab_size), "init": m.get("pretrain_init"), "seeds": (int(m.seed), int(s.seed))}
    ok = d1 == want1 and d2 == want2 and facts == {
        "precision": "fp16", "rand_router": True, "keep all": True, "990 is a save": True, "updates": 3300, "exposure": 205920,
        "vocab": 85680, "init": None, "seeds": (42, 43)}
    record("XM1 the configs: the diffs are the intended keys", ok, f"r_mx -> r_mm5b {d1}; -> r_mm5b_s43 {d2}; {facts}")
    stray = TM.compose(ARMS[42], ["learning_rate=0.002"])
    record("XM1 control: a stray key is seen", _diff(r, stray) != want1, f"{_diff(r, stray)}")


def _members(st) -> list:
    return [tuple(map(tuple, st.members(q))) for q in range(int(st.total))]


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()[:16]


def xm2() -> None:
    sig = {}
    for seed in (42, 43):
        # H-full's own seed sets its MM-5B stream (its specialist's order); its seed-43 run is hfull at seed=43
        p, r = _plan(ARMS[seed]), _plan(R_ARMS[seed])
        h = _plan(HFULL, [f"seed={seed}", "thread1.replay.record=null"] if seed == 43 else [])
        sc, bad = p.schedule, []
        for x in OLD_TASKS:
            a, b = _members(p.task_streams[x]), _members(r.task_streams[x])
            sig[(seed, x)] = _sha(a)
            if a != b:
                bad.append(f"{x} differs from R-mx's")
        a, b = _members(p.task_streams["mm5b"]), _members(h.task_streams["mm5b"])
        sig[(seed, "mm5b")] = _sha(a)
        if a != b:
            bad.append("mm5b differs from H-full's")
        slots = np.asarray(sc.task_slots)
        task = int(slots.sum())
        if not (sc.updates == 3300 and len(sc.codes) == 52800 and slots.max() - slots.min() <= 1):
            bad.append(f"updates {sc.updates}, slots {slots.min()}-{slots.max()}")
        if sum(sc.totals[x] for x in OLD_TASKS + ("mm5b",)) != task or sum(sc.totals.values()) != 52800:
            bad.append("totals do not add up")
        rt = r.schedule.totals
        record(f"XM2 seed {seed}: the other tasks' streams are R-mx's and MM-5B's is H-full's", not bad,
               f"mm5b {sc.totals['mm5b']} of {task} task micro-batches ({sc.totals['mm5b'] / task:.1%}), {task / 52800:.1%} of all; "
               f"replay {sc.totals['single'] + sc.totals['temporal']} (R-mx {rt['single'] + rt['temporal']}); slots an update "
               f"{slots.min()}-{slots.max()}; problems {bad or 'none'}")
    same = [x for x in OLD_TASKS + ("mm5b",) if sig[(42, x)] == sig[(43, x)]]
    record("XM2 control: seed 42's streams against seed 43's", not same, f"streams equal: {same or 'none'}")


def _want_classes(key, ids: torch.Tensor, am: torch.Tensor) -> torch.Tensor:
    """Each position's class in an MM-5B micro-batch, position by position in plain Python: the next token's id range, a map
    code's level the task token that opened its block."""
    from eo.data import map_vocab as MV
    from eo.data import temporal_vocab_nc as TV
    lay = MV.for_total(85680)
    lo, n = lay.slot(MV.COMPACT_ARM)
    img = {m: TV.get_modality(m) for m in ("S2L2A", "S1GRD", "DEM", "NDVI", "S1RTC", "LULC")}
    task = {int(lay.bo(f"mm5b_l{lv}")): lv for lv in (1, 2, 3)}
    out = torch.full_like(ids, -1)
    for r in range(ids.shape[0]):
        level = None
        row, real = ids[r].tolist(), am[r].tolist()
        for t in range(len(row) - 1):
            if row[t] in task:
                level = task[row[t]]
            v = row[t + 1]
            if lo <= v < lo + n:
                name = f"MAP_MM5B_L{level}"
            elif v in task:
                name = "Task"
            else:
                name = next((m for m, i in img.items() if i.codebook_offset <= v < i.codebook_offset + i.codebook_size), None)
                name = name or ("delim" if real[t] else "pad")
            out[r, t] = key.classes.index(name)
    return out


def xm3() -> None:
    from eo.data import map_vocab as MV
    from eo.data import thread1_mix as TM
    from eo.routing import mx_classes as MX
    t0 = time.time()
    cfg = TM.compose(ARMS[42])
    key = MX.for_config(cfg)
    ds = _train(ARMS[42])
    lay = MV.for_total(85680)
    at = np.flatnonzero(ds.schedule.codes == TM.ALL_STREAMS.index("mm5b"))
    tok = {int(lay.bo(f"mm5b_l{lv}")): lv for lv in (1, 2, 3)}
    bad, orders, ctl_in, ctl_first, by, n = [], set(), [], [], {}, 0
    # five picks over the run, then the stream's next micro-batches until all 15 written orders have been checked
    picks = [at[0], at[1], at[len(at) // 3], at[len(at) // 2], at[-1]] + list(at[2:40])
    done = 0
    for i in picks:
        if done >= 5 and len(orders) == 15:
            break
        done += 1
        b = ds[int(i)]
        ids, mids, am = b["input_ids"], b["modality_ids"], b["attention_mask"]
        want = _want_classes(key, ids, am)
        s, comb = key.stream_class(ids, mids, am)
        got = key.position_class(ids, mids, am)
        base = key.streams.index("mm5b") * len(key.classes)
        if s != "mm5b" or not torch.equal(comb, torch.where(got >= 0, got + base, got)):
            bad.append(f"#{i}: stream {s} or its combined index")
        if not torch.equal(got, want):
            bad.append(f"#{i}: {int((got != want).sum())} positions")
        n += int((got >= 0).sum())
        for c, k in zip(*torch.unique(got[got >= 0], return_counts=True)):
            by[key.classes[int(c)]] = by.get(key.classes[int(c)], 0) + int(k)
        for r in range(ids.shape[0]):
            orders.add("".join(str(tok[v]) for v in ids[r].tolist() if v in tok))
        ctl_in.append(int((MX.input_frame_class(key, ids, mids, am) != want).sum()))
        first = got.clone()                      # every map code under its row's first level
        lv0 = torch.tensor([key.classes.index(f"MAP_MM5B_L{next(tok[v] for v in ids[r].tolist() if v in tok)}")
                            for r in range(ids.shape[0])]).unsqueeze(1).expand_as(got)
        m = got >= key.classes.index("MAP_MM5B_L1")
        first[m] = lv0[m]
        ctl_first.append(int((first != want).sum()))
    record("XM3 MM-5B's class key equals a plain recount from the ids", not bad and len(orders) == 15,
           f"{done} micro-batches, {n:,} positions, {len(orders)} written orders {sorted(orders)}; {by}; off {bad or 'none'}; "
           f"{time.time() - t0:.0f} s")
    record("XM3 control: the input frame", min(ctl_in) > 0, f"positions off {ctl_in}")
    record("XM3 control: every map code under its row's first level", min(ctl_first) > 0, f"positions off {ctl_first}")
    b = ds[int(at[0])]
    ids, mids, am = b["input_ids"], b["modality_ids"], b["attention_mask"]
    a = ids.clone()
    a[0, 0] = int(lay.bo("PASTIS"))
    c = ids.clone()
    for t in tok:
        c[0][c[0] == t] = int(lay.eo_map)
    plain = MX.MixKey(85680)
    ref = {"another task's token": _raises(lambda: key.position_class(a, mids, am)),
           "a map code before any task token": _raises(lambda: key.position_class(c, mids, am)),
           "the key without the option": _raises(lambda: plain.stream_class(ids, mids, am), ValueError, KeyError)}
    record("XM3 refusals", all(ref.values()), "; ".join(f"{k}: {'raised' if v else 'NOT raised'}" for k, v in ref.items()))


def xm4() -> None:
    from eo.data import thread1_mix as TM
    from eo.routing import mx_classes as MX
    src = subprocess.check_output(["git", "show", f"{PARENT}:eo/routing/mx_classes.py"], cwd=str(REPO), text=True)
    if src == (REPO / "eo/routing/mx_classes.py").read_text():
        record("XM4 the parent's class file", False, "equals this tree's, so there is nothing to compare")
        return
    p = OUT / "parent_mx_classes.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(src)
    spec = importlib.util.spec_from_file_location("parent_mx_classes", p)
    old = importlib.util.module_from_spec(spec)
    sys.modules["parent_mx_classes"] = old
    spec.loader.exec_module(old)
    ds = _train(ARMS[42])
    k_old, k_new, k_on = old.MixKey(85680), MX.for_config(TM.compose(R_ARMS[42])), MX.for_config(TM.compose(ARMS[42]))
    bad, n = [], 0
    if (old.CLASSES, old.STREAMS) != (k_new.classes, k_new.streams) or (old.CLASSES, old.STREAMS) != (MX.CLASSES, MX.STREAMS):
        bad.append("the names")
    if old.primary_cells() != MX.primary_cells():
        bad.append("the primary cells")
    if k_on.classes[:len(old.CLASSES)] != old.CLASSES or k_on.streams[:len(old.STREAMS)] != old.STREAMS:
        bad.append("the option does not append")
    for t in ("task_ids", "other_task_ids"):
        if getattr(k_old, t) != getattr(k_new, t):
            bad.append(t)
    for s in TM.STREAMS:
        at = np.flatnonzero(ds.schedule.codes == TM.ALL_STREAMS.index(s))
        for i in (at[0], at[len(at) // 2], at[-1]):
            b = ds[int(i)]
            a = (b["input_ids"], b["modality_ids"], b["attention_mask"])
            so, co = k_old.stream_class(*a)
            sn, cn = k_new.stream_class(*a)
            po = k_old.position_class(*a)
            slot = [torch.equal(k_old.table_slot_key(*a), k.table_slot_key(*a)) for k in (k_new, k_on)]
            n += 1
            if so != sn or not torch.equal(co, cn) or not torch.equal(po, k_on.position_class(*a)) or k_on.stream(a[0]) != so \
                    or not all(slot):
                bad.append(f"{s}#{i}")
    record("XM4 the cell's arms keep their class key", not bad,
           f"{n} micro-batches of {len(TM.STREAMS)} streams against {PARENT}'s file; off {bad or 'none'}")
    b = ds[int(np.flatnonzero(ds.schedule.codes == TM.ALL_STREAMS.index("mm5b"))[0])]
    record("XM4 control: the parent's key raises on an MM-5B micro-batch",
           _raises(lambda: k_old.stream_class(b["input_ids"], b["modality_ids"], b["attention_mask"]), ValueError, KeyError),
           "so the option was needed")


#: the smoke: verify_mor_mx's micro-batches, MM-5B at a tenth of its exposure
MM_SMOKE = ["thread1.tasks.mm5b.exposure=20592"]


def xm5() -> None:
    from eo.data import thread1_mix as TM
    from eo.routing import mx_classes as MX
    gx = _gx()
    rel = "mor_mm5b/gate/cpu_r_mm5b"
    d = gx._save_dir() / "pretrain" / rel
    if d.exists():
        shutil.rmtree(d)
    t0 = time.time()
    r, d = gx._pretrain(rel, ARMS[42], gx.RUN_SMOKE + MM_SMOKE + ["precision=fp32"], device="cpu")
    sec = time.time() - t0
    if r.returncode != 0:
        record("XM5 pretrain.py, 2 updates", False, f"exit {r.returncode}: {(r.stdout + r.stderr)[-600:]}")
        return
    cfg = TM.compose(ARMS[42], gx.SMOKE + MM_SMOKE)
    ds, key = _train(ARMS[42], gx.SMOKE + MM_SMOKE), MX.for_config(cfg)
    M, bad = ds.microbatches_per_update, []
    lines = gx._log_lines(d)
    hdr, rows = gx._depth_lines(d)
    if list(hdr.get("streams", [])) != list(key.streams) or list(hdr.get("stream_classes", [])) != list(key.classes):
        bad.append("the header's names")
    count, info = {}, []
    for u in (0, 1):
        want = {("ben" if (s := ds.stream_at(i)[0]).startswith("ben") else s) for i in range(u * M, (u + 1) * M)}
        x = lines[u]
        got = {k[len("loss_stream_"):] for k in x if k.startswith("loss_stream_")}
        if got != want or not np.isfinite([float(x["loss"]), float(x["grad_norm"])]).all():
            bad.append(f"update {u + 1}: streams {sorted(got)} for {sorted(want)}, loss {x['loss']}")
        rec = np.zeros((len(key.streams), len(key.classes)), dtype=np.int64)
        for i in range(u * M, (u + 1) * M):
            b = ds[i]
            s, c = key.stream(b["input_ids"]), key.position_class(b["input_ids"], b["modality_ids"], b["attention_mask"])
            rec[key.streams.index(s)] += np.bincount(c[c >= 0].numpy(), minlength=len(key.classes))
        count[u] = rec
        line = np.asarray([y for y in rows if y["step"] == u + 1][-1]["counts"]).reshape(*rec.shape, -1)
        if not np.array_equal(line.sum(-1), rec):
            bad.append(f"update {u + 1}: {int((line.sum(-1) != rec).sum())} (stream, class) cells off")
        mm = line[key.streams.index("mm5b"), key.classes.index("MAP_MM5B_L1"):]
        info.append(f"update {u + 1}: loss {float(x['loss']):.3f}, MM-5B map positions by level and depth {mm.tolist()}")
        if u == 0:
            other = line.sum(-1)
    if not any(count[u][key.streams.index("mm5b")].sum() for u in (0, 1)):
        bad.append("no MM-5B micro-batch in either update")
    if abs(float(lines[0]["loss"]) - np.log(85680)) > 1.0:
        bad.append(f"update 1's loss {lines[0]['loss']} is not near ln V")
    record("XM5 pretrain.py, 2 updates of r_mm5b on the CPU", not bad, f"{sec:.0f} s; {'; '.join(info)}; problems {bad or 'none'}")
    record("XM5 control: update 1's line against update 2's micro-batches", not np.array_equal(other, count[1]),
           f"{int((other != count[1]).sum())} (stream, class) cells off")


def xm6() -> None:
    """The records: R's construction (eo/scripts/verify_codetable.py CT10: the plan's settings with the workstation's site
    paths replaced by the strings the jobs pass on lts4, written by write_data_record), and MM-5B's root beside them."""
    from eo.data import temporal_dataset as TD
    spec = importlib.util.spec_from_file_location("verify_codetable", REPO / "eo/scripts/verify_codetable.py")
    V = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(V)
    _gx()

    def write(arm, seed, tag):
        ovs = V._site(seed) + ([f"thread1.tasks.mm5b.overrides=['seg.root={MM5B_WS}']"] if arm in ARMS.values() else [])
        mapped = V._to_lts4(_plan(arm, ovs).settings)
        text = json.dumps(mapped).replace(f"seg.root={MM5B_WS}'", f"seg.root={MM5B_LTS4}'").replace(
            f'seg.root={MM5B_WS}"', f'seg.root={MM5B_LTS4}"')
        d = OUT / f"rec_{tag}_s{seed}"
        if d.exists():
            shutil.rmtree(d)
        p = TD.write_data_record(d, json.loads(text))
        return p, hashlib.sha256(p.read_bytes()).hexdigest()
    sha, left, bad = {}, [], []
    for seed in (42, 43):
        _, got = write(R_ARMS[seed], seed, "r")
        ref = hashlib.sha256((R_RECORDS / f"r{seed}_temporal_data.json").read_bytes()).hexdigest()
        if got != ref:
            bad.append(f"R{seed}: {got[:12]} for {ref[:12]}")
        p, sha[seed] = write(ARMS[seed], seed, "rmm5b")
        if "/data/enric" in p.read_text():
            left.append(seed)
        j = json.loads(p.read_text())
        mm = (j.get("settings", j)).get("tasks", {}).get("mm5b", {})
        if f"seg.root={MM5B_LTS4}" not in json.dumps(mm):
            bad.append(f"seed {seed}: MM-5B's root string is not lts4's: {mm.get('overrides')}")
    record("XM6 R42's and R43's records are reproduced byte for byte, and R-mm5b's are built the same way", not bad and not left,
           f"problems {bad or 'none'}; workstation paths left in {left or 'none'}; R-mm5b seed 42 {sha[42]}, seed 43 {sha[43]}")
    record("XM6 control: the two seeds' records differ", sha[42] != sha[43], f"{sha[42][:12]} and {sha[43][:12]}")
    (OUT / "expected_records.json").write_text(json.dumps({str(k): v for k, v in sha.items()}, indent=1) + "\n")


CHECKS = {"XM1": xm1, "XM2": xm2, "XM3": xm3, "XM4": xm4, "XM5": xm5, "XM6": xm6}


def main() -> int:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(CHECKS))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    OUT = a.out
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    t0 = time.time()
    for k in a.only.split(","):
        try:
            CHECKS[k]()
        except Exception as e:                       # noqa: BLE001  a check that dies is a check that failed
            import traceback
            traceback.print_exc()
            record(f"{k} ran", False, f"{type(e).__name__}: {e}")
    ok = bool(RESULTS) and all(r["ok"] for r in RESULTS)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO), capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "-uall"], cwd=str(REPO), capture_output=True, text=True).stdout.split()
    (OUT / f"gate_{a.only.replace(',', '_')}.json").write_text(json.dumps(
        {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "passed": ok, "head": head, "dirty": dirty, "checks": RESULTS}, indent=1) + "\n")
    print(f"{'ALL PASS' if ok else 'FAIL'}: {sum(r['ok'] for r in RESULTS)} of {len(RESULTS)} in {time.time() - t0:.0f} s", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
