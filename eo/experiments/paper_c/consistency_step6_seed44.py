#!/usr/bin/env python
"""Paper C, consistency, Step 6 (docs/plans/paper_c_mm5b_accuracy.md, 6.15): S', our MM-5B decoder, at a third seed, 44.

Nothing of the read is new: 6.4's gated file (consistency_step6_read.py, pinned by sha256) builds the model, generates,
decodes and reads; this adds the model s5_44 to its table, gives it a folder of its own, and prints three seeds beside two.
Said before any number: seed 44 was added after S' was read on test, and is reported so. The two-seed verdicts stand as read.
The three-seed mean and seed gap (the mean absolute difference over all pairs of seeds; for two seeds, their difference) are
printed beside them, whatever they are, with the agreement of the three levels beside the accuracy.

    on lts4, from the checkout seeds 42 and 43's maps came from (S44_CODE = code_s6read), this file pushed beside the output:
      weights                                      G1: the model holds its selected save's tensors; control: seed 42's differ
      gen --role sel|test --path P                 S''s own settings: A100, bf16, batch 256, K = 8, the same sampling seeds
    on the workstation:
      decode --role sel|test --path P              (a2seg, TITAN V)
      score                                        (.venv, CPU) the selection crops, as tmft/ours_selection/score.json
      table                                        (.venv, CPU) three seeds beside two, from 6.4's read of all crops
      check                                        (.venv, CPU) before any run: see cmd_check
The full read of the seven paths is 6.4's own `read --crops all --models s5_44`, through `read` here.
Environment: S44_OUT (default step6/seed44/read), S44_DATA (the 5% root), S44_RUNS; on lts4 also S44_CODE.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

SITE = "S44_CODE" in os.environ
CODE = Path(os.environ.get("S44_CODE") or Path(__file__).resolve().parents[3])
STEP6 = Path("/data/enric/reports/paper_c/consistency/step6")
OUT = Path(os.environ.get("S44_OUT", STEP6 / "seed44/read"))
DATA = Path(os.environ.get("S44_DATA", "/data/enric/data/mm5b_r5"))
RUNS = Path(os.environ.get("S44_RUNS", "/data/enric/runs/pretrain"))
OURS_SEL = Path("/data/enric/reports/paper_c/consistency/tmft/ours_selection")          # seeds 42 and 43, stored
READ_SHA256 = "c5fa33260c472d86cf4fae9d5a4710691027b39f14794d345eefdcfcb37344e3"        # 6.4's gated file
TAG, N_SEL, DIR = "s5_44", 1788, ("dir1", "dir2", "dir3")
OLD = ("s5_42", "s5_43")


def load():
    """6.4's module with s5_44 in its table, and OUT, the data and the runs of this machine."""
    os.environ["STEP6_READ_OUT"] = str(OUT)
    sys.path[:0] = [str(CODE), str(CODE / "eo"), str(CODE / "eo/experiments/paper_c")]
    f = CODE / "eo/experiments/paper_c/consistency_step6_read.py"
    if hashlib.sha256(f.read_bytes()).hexdigest() != READ_SHA256:
        raise SystemExit(f"{f} is not 6.4's gated file")
    import consistency_step6_read as C
    if C.OUT != OUT:
        raise SystemExit("6.4's module was loaded for another folder")
    C.ROOT, C.TOK, C.RUNS = DATA, DATA / "mm5b" / "tok", RUNS
    if SITE:
        head = (CODE / ".git/HEAD").read_text().strip()
        C.fork_commit = lambda: head[:7]                     # the pods have no git
    base = RUNS / C.BASE.relative_to("/data/enric/runs/pretrain")
    for t in OLD:
        run = RUNS / C.S5_RUNS[C.MODELS[t]["seed"]]
        C.MODELS[t].update(run=run, ckpt=C.selected_save(run), init_from=base)
    run = RUNS / "a2_seg" / (OUT / "run.txt").read_text().strip()
    C.MODELS[TAG] = {"kind": "lora", "config": "eo_seg/mm5b_s5", "seed": 44, "run": run, "ckpt": C.selected_save(run), "init_from": base}
    C.CONTROL_OF[TAG], C.MODEL_PATHS[TAG] = "s5_42", tuple(C.PATHS)
    return C


def on_selection(C):
    """The module with the 1,788 selection crops where it has the test crops; outputs under OUT/sel."""
    import pandas as pd

    def views():
        v = pd.read_parquet(C.TOK / "views.parquet")
        t = set(v[v.split == "test"].scene)
        v = v[v.split == "val"].sort_values("view").reset_index(drop=True)
        if len(v) != N_SEL or (v.k != 0).any() or v.scene.nunique() != 15 or set(v.scene) & t:
            raise RuntimeError(f"not the {N_SEL} selection crops at k = 0 over 15 scenes, apart from the test scenes")
        v["in_60"] = True
        return v

    def dataset():
        from eo.data import map_vocab as MV
        from eo.data import mm5b_dataset as MD
        lay = MV.for_total(C.VOCAB)
        ds = MD.MM5BDataset(MD.MM5BSpec(split="val", root=C.ROOT, base_vocab=lay.base_vocab, map_layout=lay.name, fmt="mix"),
                            max_length=MD.length_of("123"), seed=42)
        if not np.array_equal(ds.views.view.values, views().view.values) or not np.array_equal(ds.seq_order, np.arange(C.G)):
            raise RuntimeError("the dataset's selection views or its raster order are not as expected")
        return ds
    C.test_views, C.mm5b_test_ds, C.base_dir = views, dataset, lambda smoke: OUT / "sel"
    return C


def run(C, *argv) -> int:
    sys.argv = ["consistency_step6_read.py", *argv]
    return C.main()


def role(C, a):
    return on_selection(C) if a.role == "sel" else C


def cmd_weights(C, a) -> int:
    return run(C, "weights", "--models", TAG)


def cmd_gen(C, a) -> int:
    if a.role == "sel" and a.path not in DIR:
        raise SystemExit("the selection crops hold the three levels written alone only, as for seeds 42 and 43")
    C = role(C, a)
    m = C.base_dir(False) / "gen" / TAG / a.path / "metadata.json"
    if m.exists() and json.loads(m.read_text()).get("cache_ok") is not True:
        raise SystemExit(f"{m.parent}: its cache gate (G2) did not pass; a failed gate is never resumed")
    return run(C, "gen", "--model", TAG, "--path", a.path, "--expect-gpu", "A100", "--precision", "bf16", "--batch", "256",
               "--max-minutes", str(a.max_minutes))


def cmd_decode(C, a) -> int:
    return run(role(C, a), "decode", "--model", TAG, "--path", a.path, "--expect-gpu", "TITAN V")


def cmd_read(C, a) -> int:
    """6.4's read of the seven paths, on its own labels, floor and gates (linked into OUT; read only)."""
    return run(C, "read", "--crops", "all", "--models", TAG)


def sel_counts(C, maps: Path, sig=None) -> dict:
    v = C.test_views()
    lab = C.TOK / "LABELS_L3"
    at = {int(s): i for i, s in enumerate(np.load(lab / "samples.npy"))}
    y = np.load(lab / "labels.npy", mmap_mode="r")
    par = {1: C.P1, 2: C.P2, 3: np.arange(19, dtype=np.uint8)}
    out = {}
    for lv in C.LEVELS:
        n, x = C.NCLS[lv], np.load(maps / f"dir{lv}_L{lv}.npy", mmap_mode="r")
        cm = np.zeros((n, n), np.int64)
        for i, s in enumerate(v.sample_idx):
            q, t = C.vote(np.asarray(x[i if sig is None else sig[i]]), n + 1), par[lv][np.asarray(y[at[int(s)]])]
            cm += np.bincount((t[t > 0].astype(np.int64) - 1) * n + q[t > 0] - 1, minlength=n * n).reshape(n, n)
        out[lv] = cm
    return out


def cmd_score(C, a) -> int:
    C = on_selection(C)
    stored = json.loads((OURS_SEL / "score.json").read_text())["models"]
    if any(not np.array_equal(cm, stored["s5_42"][f"L{lv}"]["cm"]) for lv, cm in sel_counts(C, OURS_SEL / "maps/s5_42").items()):
        raise SystemExit("seed 42's stored selection maps do not give its stored counts")
    d = OUT / "sel/maps" / TAG
    own, other = sel_counts(C, d), sel_counts(C, d, C.derangement(N_SEL, 0))
    r = {f"L{lv}": {"full": 100 * float(C.miou(own[lv])), "ctrl": 100 * float(C.miou(other[lv])), "cm": own[lv].tolist()} for lv in C.LEVELS}
    ok = all(z["ctrl"] < 0.5 * z["full"] for z in r.values())
    C.dump(OUT / "sel/score.json", {"when": C.now(), "ok": ok, "models": {TAG: r}})
    print(ok, {k: (round(z["full"], 2), round(z["ctrl"], 2)) for k, z in r.items()})
    return 0 if ok else 1


def pair_gap(x) -> float:
    """The seed gap: the mean absolute difference over all pairs. Unlike the range, a further seed can make it smaller."""
    return float(np.mean([abs(a - b) for i, a in enumerate(x) for b in x[i + 1:]]))


def seeds_line(x: list) -> dict:
    """x: seeds 42, 43, 44, unrounded."""
    return {"seeds": x, "mean_two": float(np.mean(x[:2])), "gap_two": pair_gap(x[:2]), "mean_three": float(np.mean(x)),
            "gap_three": pair_gap(x), "range_three": float(np.ptp(x))}


JOINT, OWN = "one vote for all three levels", "each level's own vote"


def agreement(models: dict) -> dict:
    """models: seeds 42, 43 and 44's own parts of 6.4's reads. By how the three levels were written, each number with the vote its maps
    come from: the three maps' agreement (6.4's cc, stored for the joint vote); the share of labelled pixels with all three levels
    right (%), joint where the levels were written in one sequence, by level where each was written alone (the TerraMind plan's Section
    14 counts them so); mIoU at L3, stored for the level's own vote only."""
    out = {}
    for p in ("dir", "chain", "rev"):
        alone = p == "dir"
        get = {"cc": (JOINT, lambda m: share(m[p]["joint_vote"]["cc"])),
               "all_right": (OWN, lambda m: 100 * share(m["full_path_acc_vote"][p])) if alone else
                            (JOINT, lambda m: 100 * share(m[p]["joint_vote"]["full_path_acc"])),
               "miou_L3": (OWN, lambda m: 100 * share(m["miou"][p]["3"]))}
        for k, (vote, f) in get.items():
            out[f"{p}_{k}"] = dict(seeds_line([f(models[t]) for t in (*OLD, TAG)]), vote=vote)
    return out


def share(x) -> float:
    return float(x["point"] if isinstance(x, dict) else x)


def cmd_table(C, a) -> int:
    W = C.boot_weights(29)
    sha = hashlib.sha256(W.tobytes()).hexdigest()
    z = {t: np.load(f) for t, f in ((OLD[0], STEP6 / "read/read_all_cms.npz"), (TAG, OUT / f"read_all_{TAG}_cms.npz"))}
    z[OLD[1]] = z[OLD[0]]
    if any(str(q["W_sha256"]) != sha for q in z.values()):
        raise SystemExit("the reads used another resampling of the scenes")
    res, md = {"when": C.now(), "test": {}, "selection": {}}, [
        "Seed 44 was added after S' was read on test. The two-seed verdicts stand as read.", "",
        "| Crops | Decision | Level | Seed 42 | Seed 43 | Seed 44 | Mean of two | Seed gap | Mean of three [95%] | Seed gap | Range |",
        "|" + "---|" * 11]

    def row(crops, name, lv, r, ci=None):
        md.append(f"| {crops} | {name} | L{lv} | " + " | ".join(f"{s:.2f}" for s in r["seeds"]) + f" | {r['mean_two']:.2f} | {r['gap_two']:.2f}"
                  f" | {r['mean_three']:.2f}" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "") + f" | {r['gap_three']:.2f} | {r['range_three']:.2f} |")
    for name in C.GAP_NAMES:
        for lv in C.LEVELS:
            st = [C.miou_stat(z[t][f"{t}__{name}_{lv}"], W) for t in (*OLD, TAG)]
            r = seeds_line([100 * float(p) for p, _ in st])
            r["ci_three"] = [100 * float(q) for q in C.interval(np.mean([q for _, q in st], 0))]
            res["test"][f"{name}_{lv}"] = r
            row("test", name, lv, r, r["ci_three"])
    old, new = (json.loads(f.read_text())["models"] for f in (OURS_SEL / "score.json", OUT / "sel/score.json"))
    for lv in C.LEVELS:
        r = res["selection"][f"dir_{lv}"] = seeds_line([old[t][f"L{lv}"]["full"] for t in OLD] + [new[TAG][f"L{lv}"]["full"]])
        row("selection", "dir", lv, r)
    md += ["", "Test crops only. The interval is over the 29 test scenes, not over seeds. Seed gap: the mean absolute difference over all pairs of seeds.", "",
           "| Levels written | Measure | Maps from | Seed 42 | Seed 43 | Seed 44 | Mean of two | Seed gap | Mean of three | Seed gap | Range |", "|" + "---|" * 11]
    m = json.loads((STEP6 / "read/read_all.json").read_text())["models"]
    res["agreement"] = agreement({**{t: m[t] for t in OLD}, TAG: json.loads((OUT / f"read_all_{TAG}.json").read_text())["models"][TAG]})
    say = {"dir": "each alone", "chain": "coarse to fine", "rev": "fine to coarse", "cc": "agreement (0 to 1)", "all_right": "all three right, %", "miou_L3": "mIoU at L3"}
    for key, r in res["agreement"].items():
        p, k = key.split("_", 1)
        n = 3 if k == "cc" else 2
        md.append(f"| {say[p]} | {say[k]} | {r['vote']} | " + " | ".join(f"{x:.{n}f}" for x in (*r["seeds"], r["mean_two"], r["gap_two"], r["mean_three"],
                                                                                  r["gap_three"], r["range_three"])) + " |")
    md += ["", "The 8 samples of a crop are voted in one of two ways, named in each row. The TerraMind plan's Section 14 gives the levels written "
           "alone an agreement of 0.804 (seeds 42 and 43): that is of each level's own vote, where the row above has the joint vote. The two "
           "do not contradict each other. The numbers to put beside TerraMind are Section 14's, counted there for all models alike."]
    C.dump(OUT / "table.json", res)
    (OUT / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def cmd_check(C, a) -> int:
    """Before any run, with OUT a scratch folder whose run.txt names seed 42's run and whose maps are seed 42's, as s5_44.
    1 the prompts of the selection and test crops are the ones seed 42's stored units name, in order (control: shifted by one)
    2 `read` and `score` then give seed 42's stored numbers, count for count (control: they are not seed 43's)
    3 the table's two-seed columns are 6.5's"""
    r, sel = {}, on_selection
    keep = C.test_views, C.mm5b_test_ds, C.base_dir
    for name, unit in (("sel", OURS_SEL / "gen/s5_42/dir3"), ("test", STEP6 / "read/gen/s5_42/dir3")):
        if name == "sel":
            sel(C)
        else:
            C.test_views, C.mm5b_test_ds, C.base_dir = keep
        vs = np.concatenate([np.load(f)["views"] for f in sorted(unit.glob("chunk_[0-9]*.npz"))])
        got = C.mm5b_test_ds().views.view.values
        r[f"views_{name}"] = bool(np.array_equal(got, vs) and not np.array_equal(np.roll(got, 1), vs))
    n, o = np.load(OUT / f"read_all_{TAG}_cms.npz"), np.load(STEP6 / "read/read_all_cms.npz")
    ks = [k.split("__")[1] for k in n.files if k.startswith(TAG)]
    r["test_counts_equal_seed_42"] = bool(len(ks) == 9 and all(np.array_equal(n[f"{TAG}__{k}"], o[f"s5_42__{k}"]) for k in ks))
    r["ctrl_test_counts_differ_from_seed_43"] = not any(np.array_equal(n[f"{TAG}__{k}"], o[f"s5_43__{k}"]) for k in ks)
    a1, b1 = (json.loads(f.read_text())["models"][t] for f, t in ((OUT / f"read_all_{TAG}.json", TAG), (STEP6 / "read/read_all.json", "s5_42")))
    r["test_read_equal_seed_42"] = all(a1[k] == b1[k] for k in ("dir", "chain", "rev", "miou", "full_path_acc_vote", "S1", "S2", "S3"))
    s, t = (json.loads(f.read_text())["models"] for f in (OUT / "sel/score.json", OURS_SEL / "score.json"))
    r["selection_equal_seed_42"] = all(s[TAG][k]["cm"] == t["s5_42"][k]["cm"] for k in ("L1", "L2", "L3"))
    r["ctrl_selection_differs_from_seed_43"] = all(s[TAG][k]["cm"] != t["s5_43"][k]["cm"] for k in ("L1", "L2", "L3"))
    tb, g = json.loads((OUT / "table.json").read_text())["test"], json.loads((STEP6 / "read/read_all.json").read_text())["gap"]["means"]["sprime"]
    r["table_two_seeds_equal_6_5"] = all(abs(tb[f"{n_}_{lv}"]["mean_two"] - 100 * g[n_][str(lv)]["point"]) < 1e-9 for n_ in C.GAP_NAMES for lv in C.LEVELS)
    ag, st = json.loads((OUT / "table.json").read_text())["agreement"], json.loads((STEP6 / "read/read_all.json").read_text())["models"]
    r["agreement_equal_stored"] = bool(len(ag) == 9 and all(
        ag[f"{p}_cc"]["seeds"] == [st[q][p]["joint_vote"]["cc"]["point"] for q in ("s5_42", "s5_43", "s5_42")] for p in ("dir", "chain", "rev")))
    r["all_right_as_section_14"] = bool(round(ag["dir_all_right"]["mean_two"], 1) == 61.7 and round(ag["chain_all_right"]["mean_two"], 1) == 66.7)
    r["ctrl_all_right_by_level_is_not"] = round(50 * sum(st[q]["full_path_acc_vote"]["chain"]["point"] for q in OLD), 1) != 66.7
    r["ctrl_agreement_seed_43_differs"] = all(q["seeds"][2] == q["seeds"][0] != q["seeds"][1] for q in ag.values())
    r["gap_two_is_the_difference"] = all(q["gap_two"] == abs(q["seeds"][0] - q["seeds"][1]) for q in (*tb.values(), *ag.values()))
    r["gap_three_planted"] = abs(pair_gap([0.0, 1.0, 5.0]) - 10 / 3) < 1e-12 and abs(pair_gap([0.0, 3.0, 1.0]) - 2.0) < 1e-12
    r["ok"] = all(r.values())
    C.dump(OUT / "check.json", dict(r, when=C.now(), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(json.dumps(r, indent=1))
    return 0 if r["ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("weights", "gen", "decode", "read", "score", "table", "check"))
    ap.add_argument("--role", choices=("sel", "test"), default="test")
    ap.add_argument("--path", choices=(*DIR, "chain", "rev", "oracle1", "oracle12"))
    ap.add_argument("--max-minutes", type=float, default=0.0)
    a = ap.parse_args()
    if a.cmd in ("gen", "decode") and not a.path:
        raise SystemExit("--path is needed")
    if SITE != (a.cmd in ("weights", "gen")):
        raise SystemExit("weights and gen run on lts4 (S44_CODE), the rest on the workstation")
    return globals()[f"cmd_{a.cmd}"](load(), a)


if __name__ == "__main__":
    raise SystemExit(main())
