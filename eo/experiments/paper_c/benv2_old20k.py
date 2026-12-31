#!/usr/bin/env python
"""GEO-Bench-2's 20,000 training patches of BigEarthNet in the dataset's older version, as a token root ("old20k"; Paper C, the
scaling runs; `a2seg` env, the GPU steps on the GTX Titan X).

    P=eo/experiments/paper_c/benv2_old20k.py
    python $P pairs                      # CPU: each patch's older images; the radar of the two versions, pixel by pixel
    python $P arrays                     # CPU: the set's arrays, with every token we already hold
    python $P precheck                   # GPU: the encoder against stored tokens of these patches, before any new one
    python $P tokens --rows 0:2500       # GPU: orientations 1-7 of the older optical images, resumable
    python $P recheck                    # GPU: a sample of the new tokens, encoded again
    python $P finish                     # CPU: metadata and SHA256SUMS

WHAT IT IS FOR. The patches that benv2_more.py adds carry optical images from BigEarthNet v1, while the validation images come from v2.
This set holds today's 20,000 training patches with THEIR v1 images, so a run on it differs from a run on x12 in the number of patches
and not in the version of the added images.

THE ROWS. 0-19,999 are GEO-Bench-2's training rows and 20,000-23,999 its validation rows, under their own row numbers, with today's
index, dates and labels; no test row. Every draw keyed on (seed, epoch, row) is the one of today's root.

THE TOKENS.
  Radar, every row and orientation: today's. Both versions hold the same radar pixels (`pairs` compares every training patch).
  Optical, training rows: v1's. The stored orientation keeps v1's stored tokens; the other seven are made here from v1's pixels with
  benv2_more.py's own functions (Pixels, view_input, encoder), imported and not copied. So pixels, contract, batches and card are
  those of x12's added patches: every band straight from its native size to 224 px, whereas GEO-Bench-2 stores every band at 120 px.
  Optical, validation rows: today's, every orientation.

A training patch without an older counterpart (name, pixels or stored tokens) stops `pairs`; nothing is put in its place. No label of a
test patch is read: the release's labels are loaded for its training and validation splits only.
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benv2_more as B  # noqa: E402  the builder of x4 and x12; its functions make every token here

SET, ROOT, MOD = "old20k", B.OUT / "old20k", "S2L2A"
N, N0, V = B.N_TRAIN0, B.N0, B.VIEWS
PACKED_S1 = Path("/data/enric/data/geobench2/benv2/packed/S1_vhvv.npy")            # GEO-Bench-2's radar pixels, (VH, VV) dB, by row
REC = {k: B.OUT / f"{k}_{SET}.json" for k in ("pairs", "precheck", "recheck")}


def code() -> dict:
    """What a record names as its maker: this file, and the builder whose functions it calls."""
    return {"code_sha256": B.sha256(Path(__file__)), "builder_sha256": B.sha256(Path(B.__file__)), "at": B.now()}


def v1_rows() -> np.ndarray:
    return B.rows_table()["v1_row"].to_numpy(np.int64)[:N]


# ------------------------------------------------------------------------------------------------------- the older counterparts
def cmd_pairs(a) -> None:
    import pandas as pd
    from eo.geobench.benv2 import s1_contract_order
    today = pd.read_parquet(B.TODAY / "index.parquet").iloc[:N0].reset_index(drop=True)
    assert (today["row"].to_numpy() == np.arange(N0)).all() and (today["split"].to_numpy() == np.r_[["train"] * N, ["val"] * B.N_VAL]).all()
    rel, i1 = B.release("train").set_index("patch_id"), B.v1_index()
    ids = today["patch_id"][:N]
    row1 = ids.map(rel["s2v1_name"]).map(dict(zip(i1["s2"], i1["row"])))
    no = {"no name in the release or in v1's index": ids[row1.isna()].tolist()}
    r1 = row1.dropna().to_numpy(np.int64)
    have = ids[row1.notna()].to_numpy()
    for kind, mod in (("S2", "S2L2A"), ("S1", "S1GRD")):
        no[f"no {kind} pixels"] = have[B.pack_positions(kind, len(i1))[0][r1] < 0].tolist()
        no[f"no {kind} tokens"] = have[~np.load(B.tdir(B.V1, mod) / "present.npy")[r1]].tolist()
    if any(no.values()):
        B.write_json(REC["pairs"], {"pass": False, "without an older counterpart": no, **code()})
        print(json.dumps({k: len(v) for k, v in no.items()}), "\nSTOP: these patches have no older counterpart; nothing is put in their place", flush=True)
        sys.exit(3)
    assert np.array_equal(r1, v1_rows()) and len(np.unique(r1)) == N, "the pairing differs from the larger sets'"
    s1 = i1["s1"].to_numpy()
    names = ids.map(rel["s1_name"]).to_numpy()
    # the radar, pixel by pixel (bit patterns, so a not-a-number would count too)
    now_, px = np.load(PACKED_S1, mmap_mode="r"), B.Pixels("S1GRD", len(i1))
    same = nxt = 0
    for c in range(0, N, 500):
        rows = np.arange(c, min(c + 500, N))
        old, new = px(r1[rows])["S1"], np.ascontiguousarray(s1_contract_order(np.asarray(now_[rows])))
        assert old.shape == new.shape == (len(rows), 2, 120, 120) and old.dtype == new.dtype == np.float32
        o, w = old.view(np.uint32).reshape(len(rows), -1), new.view(np.uint32).reshape(len(rows), -1)
        same, nxt = same + int((o == w).all(1).sum()), nxt + int((np.roll(o, -1, 0) == w).all(1).sum())
    tok = {m: (np.asarray(np.load(B.tdir(B.V1, m) / "tokens.npy", mmap_mode="r")[r1]), np.asarray(np.load(B.tdir(B.TODAY, m) / "tokens.npy", mmap_mode="r")[:N])) for m in B.MODS}
    out = {"patches": N, "without an older counterpart": no,
           "radar names agree": int((s1[r1] == names).sum()), "control, next patch: radar names agree": int((s1[np.roll(r1, -1)] == names).sum()),
           "radar pixels equal": same, "control, next patch: radar pixels equal": nxt,
           "radar tokens equal, stored orientation": B.same_rows(*tok["S1GRD"]), "control, next patch: radar tokens equal": B.same_rows(np.roll(tok["S1GRD"][0], -1, 0), tok["S1GRD"][1]),
           "optical tokens equal to today's, stored orientation": float((tok[MOD][0] == tok[MOD][1]).mean()),
           "optical patches wholly equal to today's": B.same_rows(*tok[MOD]),
           "by pack": B.rows_table()["pack"][:N].value_counts().to_dict()}
    out["radar is the same in both versions"] = out["radar names agree"] == same == out["radar tokens equal, stored orientation"] == N
    out["control_fails"] = max(v for k, v in out.items() if k.startswith("control")) == 0
    out["pass"] = out["radar is the same in both versions"] and out["control_fails"]
    B.write_json(REC["pairs"], {**out, **code()})
    print(json.dumps(out, indent=1), "\n" + ("PASS" if out["pass"] else "FAIL"), flush=True)
    sys.exit(0 if out["pass"] else 1)


# ------------------------------------------------------------------------------------------------------- the arrays
def cmd_arrays(a) -> None:
    from eo.terramesh_tok.contract import CODEBOOK
    if not json.loads(REC["pairs"].read_text())["pass"]:
        raise SystemExit("`pairs` has not passed")
    if (B.tdir(ROOT / "d8", MOD) / "tokens.npy").exists():
        raise SystemExit(f"{ROOT} holds tokens already, move it aside first")
    idx, y, r1 = B.rows_table().iloc[:N0].reset_index(drop=True), np.load(B.OUT / "labels19.npy")[:N0], v1_rows()
    (ROOT / "tok").mkdir(parents=True, exist_ok=True)
    idx.assign(source=np.r_[["v1 optical, GEO-Bench-2 radar"] * N, ["geobench2"] * B.N_VAL]).to_parquet(ROOT / "tok/index.parquet", index=False)
    B.save(ROOT / "tok/labels19.npy", y)
    for mod in B.MODS:
        t, d = (np.array(np.load(B.tdir(r, mod) / "tokens.npy", mmap_mode="r")[: N0 * w]) for r, w in ((B.TODAY, 1), (B.TODAY_D8, V)))
        assert all(np.load(B.tdir(r, mod) / "present.npy")[: N0 * w].all() for r, w in ((B.TODAY, 1), (B.TODAY_D8, V)))
        p = np.ones((N0, V), bool)
        if mod == MOD:
            v1 = np.asarray(np.load(B.tdir(B.V1, mod) / "tokens.npy", mmap_mode="r")[r1])
            t[:N], d[: N * V], p[:N, 1:] = v1, 0, False
            d[: N * V: V] = v1
        assert t.shape == (N0, B.TOKENS) and d.shape == (N0 * V, B.TOKENS) and t.dtype == d.dtype == np.uint16 and max(t.max(), d.max()) < CODEBOOK[mod]
        for part, x, pr in (("tok", t, np.ones(N0, bool)), ("d8", d, p.reshape(-1))):
            e = B.tdir(ROOT / part, mod)
            e.mkdir(parents=True, exist_ok=True)
            B.save(e / "present.npy", pr)
            B.save(e / "tokens.npy", x)
        print(f"{B.now()} {mod}: tok {t.shape}, d8 {d.shape}, {int((~p).sum()):,} views to make", flush=True)


# ------------------------------------------------------------------------------------------------------- the GPU steps
def cmd_precheck(a) -> None:
    """Before any new token. Optical: patches of this set from each pack, encoded in the stored orientation, equal v1's stored tokens.
    Radar: other patches of the set, from v1's pixels in all eight orientations, equal today's tokens. Controls: the next patch's
    tokens, and for the radar the next orientation's."""
    r1, rng = v1_rows(), np.random.default_rng(3)
    pack = B.rows_table()["pack"].to_numpy()[:N]
    pick = np.concatenate([np.sort(rng.choice(np.flatnonzero(pack == p), min(a.n, int((pack == p).sum())), replace=False)) for p in B.layout_names()])
    radar = np.sort(rng.choice(N, a.n, replace=False))
    faulthandler.dump_traceback_later(B.SILENT_S, exit=True)
    n1 = len(np.load(B.tdir(B.V1, MOD) / "present.npy", mmap_mode="r"))
    encode, gpu = B.encoder(MOD)
    st = np.load(B.tdir(B.V1, MOD) / "tokens.npy", mmap_mode="r")
    t = encode(B.view_input(MOD, B.Pixels(MOD, n1)(r1[pick]), 0))
    opt = {"rows": pick.tolist(), "patches": len(pick), "equal": B.same_rows(t, st[r1[pick]]), "control, next patch": B.same_rows(t, st[r1[np.roll(pick, -1)]])}
    opt.update({"pass": opt["equal"] == len(pick), "control_fails": opt["control, next patch"] == 0})
    print(MOD, json.dumps({k: v for k, v in opt.items() if k != "rows"}), flush=True)
    encode, gpu = B.encoder("S1GRD")
    d8, px = np.load(B.tdir(B.TODAY_D8, "S1GRD") / "tokens.npy", mmap_mode="r"), B.Pixels("S1GRD", n1)(r1[radar])
    eq, cv, cp = [], [], []
    for k in range(V):
        t = encode(B.view_input("S1GRD", px, k))
        eq.append(B.same_rows(t, d8[V * radar + k]))
        cv.append(B.same_rows(t, d8[V * radar + (k + 1) % V]))
        cp.append(B.same_rows(t, d8[V * np.roll(radar, -1) + k]))
    rad = {"rows": radar.tolist(), "patches": len(radar), "equal by orientation": eq, "control, next orientation": cv, "control, next patch": cp,
           "pass": all(v == len(radar) for v in eq), "control_fails": not any(cv) and not any(cp)}
    print("S1GRD", json.dumps({k: v for k, v in rad.items() if k != "rows"}), flush=True)
    faulthandler.cancel_dump_traceback_later()
    ok = all(c["pass"] and c["control_fails"] for c in (opt, rad))
    B.write_json(REC["precheck"], {"S2L2A": opt, "S1GRD": rad, "pass": ok, "gpu": gpu, **code()})
    print("PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


def cmd_tokens(a) -> None:
    lo, hi = (int(v) for v in a.rows.split(":"))
    if not 0 <= lo < hi <= N:
        raise SystemExit(f"--rows {a.rows}: within 0:{N}, the training rows")
    pre = json.loads(REC["precheck"].read_text())
    if not (pre["pass"] and pre["code_sha256"] == code()["code_sha256"]):
        raise SystemExit("`precheck` has not passed with this script")
    r1, d = v1_rows(), B.tdir(ROOT / "d8", MOD)
    tokens, present = np.load(d / "tokens.npy", mmap_mode="r+"), np.load(d / "present.npy").reshape(N0, V)
    assert tokens.shape == (N0 * V, B.TOKENS) and present[:, 0].all() and present[N:].all()
    todo = lo + np.flatnonzero(~present[lo:hi].all(1))
    print(f"{B.now()} {MOD} rows {lo}:{hi}: {len(todo)} patches to go, {len(todo) * (V - 1):,} images", flush=True)
    if not len(todo):
        return
    faulthandler.dump_traceback_later(B.SILENT_S, exit=True)          # a stalled card ends the process with its stack
    px = B.Pixels(MOD, len(np.load(B.tdir(B.V1, MOD) / "present.npy", mmap_mode="r")))
    encode, gpu = B.encoder(MOD)
    t0 = time.time()
    for c0 in range(0, len(todo), B.CHUNK):
        faulthandler.dump_traceback_later(B.SILENT_S, exit=True)
        r = todo[c0:c0 + B.CHUNK]
        p = px(r1[r])
        for k in range(1, V):
            tokens[V * r + k] = encode(B.view_input(MOD, p, k))
        tokens.flush()
        present[r] = True
        B.save(d / "present.npy", present.reshape(-1))
    faulthandler.cancel_dump_traceback_later()
    print(f"{B.now()} {MOD} rows {lo}:{hi}: done on {gpu}, {len(todo) * (V - 1) / (time.time() - t0):.1f} images/s", flush=True)


def cmd_recheck(a) -> None:
    """New tokens encoded again: a random sample, orientations 1-7, in batches of other patches than the run's. Controls: the next
    orientation's stored tokens, and the next patch's."""
    r1, rows = v1_rows(), np.sort(np.random.default_rng(4).choice(N, a.n, replace=False))
    faulthandler.dump_traceback_later(B.SILENT_S, exit=True)
    d = B.tdir(ROOT / "d8", MOD)
    st, pr = np.load(d / "tokens.npy", mmap_mode="r"), np.load(d / "present.npy").reshape(N0, V)
    encode, gpu = B.encoder(MOD)
    p = B.Pixels(MOD, len(np.load(B.tdir(B.V1, MOD) / "present.npy", mmap_mode="r")))(r1[rows])
    eq, cv, cp = [], [], []
    for k in range(1, V):
        t = encode(B.view_input(MOD, p, k))
        eq.append(B.same_rows(t, st[V * rows + k]))
        cv.append(B.same_rows(t, st[V * rows + (k % (V - 1)) + 1]))
        cp.append(B.same_rows(t, st[V * np.roll(rows, -1) + k]))
    faulthandler.cancel_dump_traceback_later()
    out = {"block": [0, N], "rows": rows.tolist(), "complete": bool(pr.all()), "patches": len(rows), "equal by orientation": eq,
           "control, next orientation": cv, "control, next patch": cp, "control_fails": not any(cv) and not any(cp)}
    out["pass"] = out["complete"] and all(v == len(rows) for v in eq) and out["control_fails"]
    B.write_json(REC["recheck"], {**out, "gpu": gpu, **code()})
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}), "\n" + ("PASS" if out["pass"] else "FAIL"), flush=True)
    sys.exit(0 if out["pass"] else 1)


# ------------------------------------------------------------------------------------------------------- the finished set
def cmd_finish(a) -> None:
    if not all(json.loads(p.read_text())["pass"] for p in REC.values()):
        raise SystemExit("a check has not passed")
    for mod in B.MODS:
        for part, w in (("tok", 1), ("d8", V)):
            d = B.tdir(ROOT / part, mod)
            if not np.load(d / "present.npy").all():
                raise SystemExit(f"{d}: rows are missing")
            kw = dict(task=f"benv2_more {SET}" + (" dihedral views" if w == V else ""), n_rows=N0 * w, n_present=N0 * w, complete=True,
                      rows=f"0-{N - 1} GEO-Bench-2 train, {N}-{N0 - 1} GEO-Bench-2 val (index.parquet: source, v1_row)",
                      tokens="training rows: BigEarthNet v1's optical images (eo/ben/preprocess.py); validation rows: today's" if mod == MOD
                      else "today's; the radar is the same in both versions")
            if w == V:
                kw.update(views=V, layout="patch-major: row 8 i + k = index row i in view k (eo/geobench/s2.dihedral)")
            B.write_json(d / "metadata.json", B.token_meta(mod, B.tdir(B.V1 if mod == MOD else B.TODAY, mod), **kw))
    for part in ("tok", "d8"):
        B.sums(ROOT / part)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("pairs", "arrays", "finish"):
        sub.add_parser(c)
    for c in ("precheck", "recheck"):
        sub.add_parser(c).add_argument("--n", type=int, default=96)
    sub.add_parser("tokens").add_argument("--rows", required=True, help="first:last+1, training rows")
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
