#!/usr/bin/env python
"""MM-5B's task tokens in eo/data/map_vocab.py: the gate (Paper C's consistency thread, Step 4, build step 2; `.venv`, CPU).

    source .venv/bin/activate
    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_mm5b_tokens.py [--tree DIR] [--parent REV] [--out DIR]

The tag "mm5b" (map_vocab.TASK_TAGS) names three task rows no M arm trains as MM-5B's L1, L2 and L3 tokens: SPARE1,
LULC and BURNSCARS. No id moves. `--tree` is the tree under test (default: this file's repository as it stands), and
`--parent` the commit whose ids it must keep (default HEAD, read from `git archive`). Every dump runs in its own
subprocess (`python -I`, its tree first on sys.path), so one tree's modules never meet another's. Each check has a
control that must fail:

  K1  No id moves. The dump of every layout value equals the parent's. That covers the full layout over nc and v1,
      map_c, for_total's three sizes, map_vocab's and map_vocab_c's registry surfaces, every arm's and alias's slot,
      and bo() and map_block for every name the parent resolves. Every probe the parent refuses is still refused,
      the tag's three names aside. Control: the tree with SPARE1 and LULC swapped in TASKS differs.
  K2  The readers. The task ids that these resolve equal the parent's:
        - seg_dataset's two lines, MV.for_base(spec.base_vocab, spec.map_layout).bo(spec.task);
        - StreamClassifier(85,680).tasks;
        - MixKey(85,680).task_ids and .other_task_ids;
        - init.untrained_map_rows on the M arms' data records.
      Control: the tree with PASTIS and SPARE1 swapped moves every one of them.
  K3  The tag. bo() of mm5b_l1, mm5b_l2 and mm5b_l3 is SPARE1's, LULC's and BURNSCARS's row in map_c and in both
      full layouts, and map_block opens with it. Controls: mm5b_l4 and MM5B_L1 are refused, and the parent refuses
      mm5b_l1.
  K4  The guard. check_distinct_rows passes the M arms' three map tasks beside the tag's three names. Controls: each
      is refused: lulc beside mm5b_l2, burnscars beside mm5b_l3, SPARE1 beside mm5b_l1, an unknown name.
  K5  The tag's own rules. tag_problems() finds nothing in TASK_TAGS. Controls: tags that shadow lulc, use SPARE2,
      use PASTIS, or put two names on one row each have a problem.

The rules and controls were written before any number (the consistency plan, 4.13).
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

REPO = Path(__file__).resolve().parents[2]
OUT = Path("/data/enric/reports/paper_c/consistency/step4/tokens")
RUNS = Path("/data/enric/runs/pretrain/paper_c")
TAG = {"mm5b_l1": "SPARE1", "mm5b_l2": "LULC", "mm5b_l3": "BURNSCARS"}
#: Names no layout resolved at the parent, besides the tag's own; each must stay refused.
PROBES = ("mm5b_l4", "MM5B_L1", "mm5b_L1", "mm5b", "l1", "spare1", "Lulc", "", "map", "PASTIS ")
M_TASKS = ("pastis", "cloudsen12", "kurosiwo")
TASKS_LINE = ('TASKS: Tuple[str, ...] = ("LULC", "PASTIS", "CLOUDSEN12", "KUROSIWO", "BURNSCARS", "SPARE1", "SPARE2", '
              '"SPARE3")')
SWAPS = {"swap_spare1_lulc": TASKS_LINE.replace('"LULC"', '"@"').replace('"SPARE1"', '"LULC"').replace('"@"', '"SPARE1"'),
         "swap_pastis_spare1": TASKS_LINE.replace('"PASTIS"', '"@"').replace('"SPARE1"', '"PASTIS"').replace('"@"', '"SPARE1"')}


# ------------------------------------------------------------------------------------------------- the dump (subprocess)
def _try(f):
    try:
        return f()
    except Exception as e:                                               # noqa: BLE001 -- a refusal is a value here
        return f"refused: {type(e).__name__}"


def _ranges(ids):
    out = []
    for i in ids:
        if out and out[-1][1] == int(i):
            out[-1][1] += 1
        else:
            out.append([int(i), int(i) + 1])
    return out


def _dump(tree: str, records: list) -> dict:
    """Everything a tree's map vocabulary and its readers say. Imports from `tree` only."""
    import dataclasses
    sys.path.insert(0, tree)
    from eo.data import map_vocab as MV
    from eo.data import map_vocab_c as MC
    if not Path(MV.__file__).resolve().is_relative_to(Path(tree).resolve()):
        raise RuntimeError(f"map_vocab imported from {MV.__file__}, not from {tree}")

    names = sorted(set(MV.DATASET_TASK) | set(MV.TASKS) | set(TAG) | set(PROBES))
    arms = list(MV.ARMS) + list(MV.ALIASES)

    def lay(l):
        d = {"name": l.name, "base_vocab": l.base_vocab, "slots": {a: list(v) for a, v in l.slots.items()},
             "eo_map": l.eo_map, "bo_map": dict(l.bo_map), "total": l.total, "pad_id": l.pad_id, "n_new": l.n_new,
             "record": l.record(), "full_ids": _ranges(l.full_ids()),
             "slot": {a: _try(lambda a=a: list(l.slot(a))) for a in arms},
             "bo": {n: _try(lambda n=n: int(l.bo(n))) for n in names}}
        n_tok = MV.spec(MV.COMPACT_ARM)[1]
        d["map_block"] = {n: _try(lambda n=n: [int(x) for x in l.map_block(MV.COMPACT_ARM, n, [0] * n_tok)][:2])
                          for n in names}
        return d

    def mods(ms):
        return {k: dataclasses.asdict(v) for k, v in ms.items()}

    out = {"map_vocab_file": str(Path(MV.__file__).resolve()),
           "layouts": {"full_nc": lay(MV.LAYOUT), "map_c": lay(MV.LAYOUT_C), "full_v1": lay(MV.for_base(87_664)),
                       "for_base_nc_map_c": lay(MV.for_base(81_296, MV.COMPACT))},
           "for_total": {str(t): _try(lambda t=t: [MV.for_total(t).name, MV.for_total(t).total])
                         for t in (85_680, 161_665, 168_033, 85_681, 12_345)},
           "refusals": {"map_c_over_v1": _try(lambda: MV.for_base(87_664, MV.COMPACT).total),
                        "layout_xyz": _try(lambda: MV.for_base(81_296, "xyz").total)}}
    out["surface"] = {k: getattr(MV, k) for k in ("BASE_VOCAB", "TOTAL_VOCAB_SIZE", "PAD_ID", "EO_MAP", "BO_MAP", "SLOTS",
                                                 "MODALITY_TO_ID", "ARMS", "ALIASES", "TASKS", "DATASET_TASK",
                                                 "MAP_MODALITY_ID", "N_CODES", "N_NEW", "N_NEW_C", "FULL", "COMPACT",
                                                 "COMPACT_ARM", "TOTAL_VOCAB_SIZE_C", "CELL_ARMS", "MAP")}
    out["surface"]["ID_TO_MODALITY"] = {str(k): v for k, v in MV.ID_TO_MODALITY.items()}
    out["surface"]["MODALITIES"] = mods(MV.MODALITIES)
    out["surface_c"] = {k: getattr(MC, k) for k in ("NAME", "BASE_VOCAB", "TOTAL_VOCAB_SIZE", "PAD_ID", "EO_MAP", "BO_MAP",
                                                   "SLOTS", "ARM", "MAP", "MAP_MODALITY_ID", "MODALITY_TO_ID")}
    out["surface_c"]["ID_TO_MODALITY"] = {str(k): v for k, v in MC.ID_TO_MODALITY.items()}
    out["surface_c"]["MODALITIES"] = mods(MC.MODALITIES)

    # K2: the readers, each through its own code
    from eo.finetune.init import untrained_map_rows
    from eo.routing.mx_classes import MixKey
    from eo.train.stream_losses import StreamClassifier
    key = MixKey(85_680)
    recs = {}
    for p in records:
        rec = json.loads(Path(p).read_text())
        recs[Path(p).parent.name] = _try(lambda rec=rec: _ranges(sorted(untrained_map_rows(rec, MV.LAYOUT_C))))
    out["readers"] = {
        "seg_dataset": {f"{layout}:{t}": int(MV.for_base(81_296, layout).bo(t))
                        for layout in (MV.FULL, MV.COMPACT) for t in M_TASKS},
        "stream_losses": {k: int(v) for k, v in StreamClassifier(85_680).tasks.items()},
        "mx_classes": {"task_ids": {k: int(v) for k, v in key.task_ids.items()},
                       "other_task_ids": [int(v) for v in key.other_task_ids]},
        "init_untrained_map_rows": recs}

    # K4, K5: only the tree under test has them
    if hasattr(MV, "check_distinct_rows"):
        cases = {"m_tasks_and_tag": list(M_TASKS) + list(TAG), "lulc_mm5b_l2": ["lulc", "mm5b_l2"],
                 "burnscars_mm5b_l3": ["burnscars", "mm5b_l3"], "SPARE1_mm5b_l1": ["SPARE1", "mm5b_l1"],
                 "unknown": ["pastis", "mm5b_l9"]}
        out["guard"] = {k: _try(lambda v=v: MV.check_distinct_rows(v)) for k, v in cases.items()}
    if hasattr(MV, "tag_problems"):
        planted = {"shadows_lulc": {"x": {"lulc": "SPARE1"}}, "uses_spare2": {"x": {"x_l1": "SPARE2"}},
                   "uses_pastis": {"x": {"x_l1": "PASTIS"}}, "two_on_one_row": {"x": {"x_l1": "SPARE1", "x_l2": "SPARE1"}}}
        out["tag_rules"] = {"TASK_TAGS": MV.tag_problems(MV.TASK_TAGS), "TASK_TAGS_value": MV.TASK_TAGS,
                            **{k: MV.tag_problems(v) for k, v in planted.items()}}
    return out


# ------------------------------------------------------------------------------------------------- the gate (parent process)
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_dump(tree: Path, records: list) -> dict:
    cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "--dump", "--tree", str(tree), "--records", *records]
    env = {"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"),
           "TMPDIR": os.environ.get("TMPDIR", "/tmp")}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"dump of {tree} failed:\n{r.stderr[-3000:]}")
    return json.loads(r.stdout)


def eo_copy(src: Path, dst: Path, swap: str = None) -> Path:
    """A tree holding `src`'s eo/ package only (the dump imports nothing else from a tree), with TASKS swapped if asked."""
    shutil.copytree(src / "eo", dst / "eo", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if swap:
        f = dst / "eo" / "data" / "map_vocab.py"
        s = f.read_text()
        if s.count(TASKS_LINE) != 1:
            raise RuntimeError(f"{f}: TASKS is not the line this gate swaps")
        f.write_text(s.replace(TASKS_LINE, SWAPS[swap]))
    return dst


def k1_view(d: dict, parent_names: set) -> dict:
    """K1's comparison: every layout value, and bo/map_block for the parent's names and the probes (not the tag's)."""
    keep = (parent_names | set(PROBES)) - set(TAG)
    lays = {}
    for k, l in d["layouts"].items():
        l = dict(l)
        l["bo"] = {n: v for n, v in l["bo"].items() if n in keep}
        l["map_block"] = {n: v for n, v in l["map_block"].items() if n in keep}
        lays[k] = l
    return {"layouts": lays, "for_total": d["for_total"], "refusals": d["refusals"], "surface": d["surface"],
            "surface_c": d["surface_c"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--records", nargs="*", default=[], help=argparse.SUPPRESS)
    ap.add_argument("--tree", default=str(REPO))
    ap.add_argument("--parent", default="HEAD")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if a.dump:
        print(json.dumps(_dump(a.tree, a.records), sort_keys=True))
        return 0

    t0 = time.time()
    tree = Path(a.tree).resolve()
    rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", a.parent], capture_output=True, text=True,
                         check=True).stdout.strip()
    records = sorted(str(p) for p in RUNS.glob("t1*/temporal_data.json")
                     if json.loads(p.read_text()).get("dataset") == "thread1_mix")
    if len(records) < 3:
        raise SystemExit(f"K2 needs the M arms' data records under {RUNS}: found {records}")
    with tempfile.TemporaryDirectory(prefix="mm5b_tokens_") as td:
        td = Path(td)
        par = td / "parent"
        par.mkdir()
        arch = subprocess.run(["git", "-C", str(REPO), "archive", rev, "eo"], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(par)], input=arch, check=True)
        D = {"parent": run_dump(par, records), "tree": run_dump(tree, records)}
        for s in SWAPS:
            D[s] = run_dump(eo_copy(tree, td / s, s), records)

    P, T = D["parent"], D["tree"]
    parent_names = set(P["surface"]["DATASET_TASK"]) | set(P["surface"]["TASKS"])
    res = {}

    # K1
    v_par, v_tree, v_swap = (k1_view(D[k], parent_names) for k in ("parent", "tree", "swap_spare1_lulc"))
    diff = sorted(k for k in v_par["layouts"] if v_par["layouts"][k] != v_tree["layouts"][k])
    diff += [k for k in ("for_total", "refusals", "surface", "surface_c") if v_par[k] != v_tree[k]]
    probes_refused = all(str(P["layouts"][l]["bo"][n]).startswith("refused") and
                         str(T["layouts"][l]["bo"][n]).startswith("refused") for l in P["layouts"] for n in PROBES)
    res["K1"] = {"equal": not diff, "differing": diff, "probes_refused_both": probes_refused,
                 "names_compared": sorted(parent_names | set(PROBES) - set(TAG)),
                 "control_swap_spare1_lulc_differs": v_swap != v_par}
    res["K1"]["passes"] = res["K1"]["equal"] and probes_refused
    res["K1"]["controls_fail"] = res["K1"]["control_swap_spare1_lulc_differs"]

    # K2
    rk = ("seg_dataset", "stream_losses", "mx_classes", "init_untrained_map_rows")
    res["K2"] = {"equal": {k: P["readers"][k] == T["readers"][k] for k in rk},
                 "control_swap_pastis_spare1_moves": {k: D["swap_pastis_spare1"]["readers"][k] != P["readers"][k]
                                                      for k in rk},
                 "records": sorted(T["readers"]["init_untrained_map_rows"]), "readers": T["readers"]}
    res["K2"]["passes"] = all(res["K2"]["equal"].values())
    res["K2"]["controls_fail"] = all(res["K2"]["control_swap_pastis_spare1_moves"].values())

    # K3
    k3 = {}
    for l, ld in T["layouts"].items():
        rows = {n: ld["bo_map"][r] for n, r in TAG.items()}
        k3[l] = {"rows": rows, "bo": {n: ld["bo"][n] for n in TAG},
                 "bo_is_row": all(ld["bo"][n] == rows[n] for n in TAG),
                 "map_block_opens": all(isinstance(ld["map_block"][n], list) and ld["map_block"][n][0] == rows[n]
                                        for n in TAG),
                 "refuses_l4_and_upper": all(str(ld["bo"][n]).startswith("refused") for n in ("mm5b_l4", "MM5B_L1"))}
    parent_refuses = all(str(P["layouts"][l]["bo"][n]).startswith("refused") for l in P["layouts"] for n in TAG)
    res["K3"] = {"layouts": k3, "parent_refuses_tag": parent_refuses,
                 "passes": all(x["bo_is_row"] and x["map_block_opens"] for x in k3.values()),
                 "controls_fail": all(x["refuses_l4_and_upper"] for x in k3.values()) and parent_refuses}

    # K4
    g = T.get("guard") or {}
    refused = {k: str(v).startswith("refused") for k, v in g.items() if k != "m_tasks_and_tag"}
    res["K4"] = {"guard": g, "passes": isinstance(g.get("m_tasks_and_tag"), dict),
                 "refused": refused, "controls_fail": bool(refused) and all(refused.values()) and len(refused) == 4}

    # K5
    tr = T.get("tag_rules") or {}
    planted = {k: v for k, v in tr.items() if k not in ("TASK_TAGS", "TASK_TAGS_value")}
    res["K5"] = {"tag_rules": tr, "passes": tr.get("TASK_TAGS") == [] and tr.get("TASK_TAGS_value") == {"mm5b": TAG},
                 "controls_fail": len(planted) == 4 and all(len(v) > 0 for v in planted.values())}

    gate = all(res[k]["passes"] and res[k]["controls_fail"] for k in ("K1", "K2", "K3", "K4", "K5"))
    rec = {"gate_pass": gate, "tree": str(tree), "parent": rev, "map_vocab_sha256": _sha(tree / "eo/data/map_vocab.py"),
           "gate_code_sha256": _sha(Path(__file__).resolve()), "records": records, "seconds": round(time.time() - t0, 1),
           **res}
    md = ["# MM-5B's task tokens: the gate (Step 4, build step 2; plan 4.13)", "",
          f"Tree `{tree}`, parent `{rev[:7]}`, map_vocab sha256 `{rec['map_vocab_sha256'][:12]}…`.", ""]
    for k in ("K1", "K2", "K3", "K4", "K5"):
        md.append(f"- **{k}** passes {res[k]['passes']}, controls fail {res[k]['controls_fail']}")
    md += ["", f"- K1: layouts and surfaces equal the parent's {res['K1']['equal']} (differing: {res['K1']['differing']}); "
               f"the probes refused in both {probes_refused}; control, SPARE1 and LULC swapped, differs "
               f"{res['K1']['control_swap_spare1_lulc_differs']}",
           f"- K2: readers equal the parent's {res['K2']['equal']}; control, PASTIS and SPARE1 swapped, moves "
           f"{res['K2']['control_swap_pastis_spare1_moves']}; records {res['K2']['records']}",
           f"- K3: rows {k3['map_c']['rows']} in map_c, {k3['full_nc']['rows']} in the full layout over nc; bo and "
           f"map_block agree in every layout {res['K3']['passes']}; mm5b_l4 and MM5B_L1 refused, and the parent "
           f"refuses the tag {res['K3']['controls_fail']}",
           f"- K4: the M arms' tasks beside the tag pass {res['K4']['passes']}; refused {refused}",
           f"- K5: the tag has no problem {res['K5']['passes']}; planted tags' problems {planted}",
           "", f"**Gate: {'PASS' if gate else 'FAIL'}** ({rec['seconds']} s)"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=str))
    (out / "gate.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if gate else 1


if __name__ == "__main__":
    sys.exit(main())
