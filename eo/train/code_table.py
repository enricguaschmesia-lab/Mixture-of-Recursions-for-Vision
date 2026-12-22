# eo/train/code_table.py
"""The MoR code table (CT, Paper C's MoR thread, 2026-12-21): a fixed depth for every image code, keyed by the position's
INPUT token id, for `mor.token.depth_table`'s code mode (eo/train/depth_table.py, THE CODE MODE).

WHY. The learned router of the mixture cell is mostly a per-code table: a code's depth is about the same wherever it occurs,
and the router reads what layer 0 makes of the code at the position. A table fixed at random per code is as consistent
as the learned router but learned from nothing; trained under R's recipe, it asks whether A's edge over R needs learned
placement.

THE TABLE. One depth in 1..Nr for each code of the six image codebooks, S2L2A, S1GRD, S1RTC, DEM, NDVI and LULC: ids
0..81,174, the same in every vocabulary layout (v1, nc, the temporal nc base, map_c; asserted in `codebooks`). No other id
has one (delimiters, Coords, BEN's labels, dates, map codes, padding): their positions keep the random router's own draw.

THE RULE (`build`). Per modality m, at a target load L_m = (L_1, .., L_Nr), the depth shares over the modality's tokens,
and the modality's code counts n_c:
  * order "random": a random permutation of the codebook, numpy.random.default_rng(seed + [i_m]) with i_m the modality's
    index in MODALITIES;
  * order "frequent" ("frequent deep"): codes by ASCENDING count, ties in a random order from the same generator, so
    the most frequent codes hold the last L_Nr of the mass and take depth Nr.
Walking the order, each code covers [a, b) of cumulative mass (n_c / sum n). Its depth is 1 + the number of boundaries
L_1, L_1 + L_2, .. at or below its midpoint (a + b) / 2: the first d with (a + b) / 2 < L_1 + .. + L_d. Every code takes
exactly one depth; a code straddling a boundary goes whole to the side holding its midpoint, so each realised share is
within half the mass of the codes straddling its two boundaries (`build` stores that bound). Codes with no mass take the
depth of the interval at their place.

THE FILE (JSON, `dumps` is deterministic): {"version": 1, "kind": "mor_code_table", "n": Nr, "modalities": [...],
"order": ..., "depths": {m: "3121..."}, "build": {provenance}}, one character per code. A run names the file and its
sha256; `read` refuses another hash, a missing or misshapen modality, a depth outside 1..Nr, another Nr.

  python -m eo.train.code_table build --seed 42 --load-key A42 --out eo/train/code_tables/ct_s42.json
  python -m eo.train.code_table check eo/train/code_tables/ct_s42.json     # rebuild from its provenance, byte for byte

Gate: eo/scripts/verify_codetable.py. Runs in `.venv` (numpy and torch only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch

MODALITIES = ("S2L2A", "S1GRD", "S1RTC", "DEM", "NDVI", "LULC")
KIND = "mor_code_table"
VERSION = 1
ORDERS = ("random", "frequent")
REPO = Path(__file__).resolve().parents[2]
#: the stored inputs of the CT tables (mor-codetable's design, 2026-12-21 22:58 CET): A's own top-1 depth shares on E1 at
#: checkpoint-3300 (T18; context.<m>.own_shares.<A42|A43>) and S0's train-split code counts
LOAD_JSON = "/data/enric/reports/paper_c/mor_point2/features/s5_e1.json"
COUNTS_NPZ = "/data/enric/reports/paper_c/mor_point2/features/labels/codefreq.npz"
RULE = ("per modality: the codes in the order (random: default_rng(seed + [i_m]).permutation; frequent: ascending "
        "count, ties in that permutation's order); each code covers [a, b) of cumulative train mass and takes depth 1 + "
        "#{boundaries L_1, L_1 + L_2, .. <= (a + b) / 2}")


def codebooks() -> Dict[str, tuple]:
    """{modality: (first id, codebook size)}: contiguous from 0, the same in eo_vocab (v1) and eo_vocab_nc, on which the
    temporal nc base and map_c are built."""
    from eo.data import eo_vocab as V
    from eo.data import eo_vocab_nc as N
    out, end = {}, 0
    for m in MODALITIES:
        a, b = V.get_modality(m), N.get_modality(m)
        if (a.codebook_offset, a.codebook_size) != (b.codebook_offset, b.codebook_size) or a.codebook_offset != end:
            raise AssertionError(f"{m}: image codebook ({a.codebook_offset}, {a.codebook_size}) is not v1's and nc's "
                                 f"contiguous slot from {end}")
        out[m] = (int(a.codebook_offset), int(a.codebook_size))
        end += int(a.codebook_size)
    return out


N_IDS = sum(s for _, s in codebooks().values())          # 81,175: the image ids, 0 .. N_IDS - 1
assert N_IDS == 81_175, N_IDS


def _load_vector(v, n: int, what: str) -> np.ndarray:
    L = np.asarray(v, dtype=np.float64)
    if L.shape != (n,) or not np.all(np.isfinite(L)) or bool((L < 0).any()) or abs(L.sum() - 1.0) > 1e-9:
        raise ValueError(f"{what}: a load must be {n} finite shares >= 0 summing to 1, got {v!r}")
    return L


def build(load: Dict[str, Sequence[float]], counts: Dict[str, np.ndarray], seed: Sequence[int], n: int = 3,
          order: str = "random", provenance: Optional[dict] = None) -> dict:
    """The table by THE RULE (module docstring): {"version", "kind", "n", "modalities", "order", "depths", "build"}."""
    if order not in ORDERS:
        raise ValueError(f"order {order!r} must be one of {list(ORDERS)}")
    books = codebooks()
    depths, real, bound = {}, {}, {}
    for i, m in enumerate(MODALITIES):
        L = _load_vector(load[m], n, f"load {m}")
        c = np.asarray(counts[m], dtype=np.float64)
        if c.shape != (books[m][1],) or bool((c < 0).any()) or not c.sum() > 0:
            raise ValueError(f"counts {m}: {c.shape} non-negative counts expected over the {books[m][1]} codes")
        w = c / c.sum()
        perm = np.random.default_rng(list(int(s) for s in seed) + [i]).permutation(len(c))
        if order == "frequent":
            perm = perm[np.argsort(c[perm], kind="stable")]        # ascending count, ties in the permutation's order
        wp = w[perm]
        cum = np.cumsum(wp)
        a = cum - wp
        mid = a + wp / 2.0
        edges = np.cumsum(L)[:-1]
        d = np.empty(len(c), dtype=np.int64)
        d[perm] = np.searchsorted(edges, mid, side="right")      # 0-based: #{boundaries <= midpoint}
        depths[m] = (d.astype(np.uint8) + 49).tobytes().decode("ascii")      # '1' .. str(n)
        real[m] = [float(w[d == k].sum()) for k in range(n)]
        # the code straddling each boundary (a < e < b) moves that boundary by at most half its mass
        half = [0.0] * (n + 1)
        for j, e in enumerate(edges, start=1):
            half[j] = float(wp[(a < e) & (cum > e)].sum()) / 2.0
        bound[m] = [half[k] + half[k + 1] for k in range(n)]
    out = {"version": VERSION, "kind": KIND, "n": int(n), "modalities": list(MODALITIES), "order": order,
           "depths": depths,
           "build": {"rule": RULE, "seed": [int(s) for s in seed], "load": {m: [float(x) for x in load[m]] for m in MODALITIES},
                     "realised": real, "bound": bound, **(provenance or {})}}
    return out


def dumps(table: dict) -> str:
    return json.dumps(table, indent=1) + "\n"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write(path, table: dict) -> str:
    """Write the file; returns its sha256."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    b = dumps(table).encode()
    p.write_bytes(b)
    return sha256_bytes(b)


def parse(raw: bytes, sha256: Optional[str] = None, n: Optional[int] = None) -> dict:
    """The validated table from a file's bytes: {"n", "depths": {m: (size,) int8 1..n}, "id_depth": (N_IDS,) long 0..n-1,
    "sha256", "doc"}. Raises ValueError on another hash, kind or version, Nr, a missing, extra or misshapen modality, a
    depth outside 1..n."""
    got = sha256_bytes(raw)
    if sha256 is not None and got != sha256:
        raise ValueError(f"code table sha256 {got} is not the config's {sha256}")
    try:
        doc = json.loads(raw.decode())
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"code table: not JSON ({e})")
    if not isinstance(doc, dict) or doc.get("kind") != KIND or doc.get("version") != VERSION:
        raise ValueError(f"code table: kind {doc.get('kind') if isinstance(doc, dict) else None!r} version "
                         f"{doc.get('version') if isinstance(doc, dict) else None!r}, not {KIND!r} {VERSION}")
    nn = doc.get("n")
    if isinstance(nn, bool) or not isinstance(nn, int) or nn < 2:
        raise ValueError(f"code table: n {nn!r} must be an integer >= 2")
    if n is not None and nn != int(n):
        raise ValueError(f"code table over {nn} depths, the run has {n}")
    dep = doc.get("depths")
    if doc.get("modalities") != list(MODALITIES) or not isinstance(dep, dict) or sorted(dep) != sorted(MODALITIES):
        raise ValueError(f"code table: modalities {doc.get('modalities')!r} / depths {sorted(dep) if isinstance(dep, dict) else dep!r}"
                         f" must be exactly {list(MODALITIES)}")
    books = codebooks()
    arrs, parts = {}, []
    for m in MODALITIES:
        s = dep[m]
        if not isinstance(s, str) or len(s) != books[m][1]:
            raise ValueError(f"code table: {m} must be a string of {books[m][1]} depths, got "
                             f"{type(s).__name__} of {len(s) if isinstance(s, str) else '?'}")
        a = np.frombuffer(s.encode("ascii", errors="replace"), dtype=np.uint8).astype(np.int16) - 48
        if bool((a < 1).any()) or bool((a > nn).any()):
            raise ValueError(f"code table: {m} holds a depth outside 1..{nn}")
        arrs[m] = a.astype(np.int8)
        parts.append(a.astype(np.int64) - 1)
    return {"n": nn, "depths": arrs, "id_depth": torch.from_numpy(np.concatenate(parts)), "sha256": got, "doc": doc}


def read(path, sha256: Optional[str] = None, n: Optional[int] = None) -> dict:
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"code table {p}: no such file")
    return parse(p.read_bytes(), sha256, n)


def resolve(rel: str) -> Path:
    """A config's `codes` path: relative to the repository root and inside it, so a run reads the same file from any
    checkout (the sha256 guards its content)."""
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise ValueError(f"mor.token.depth_table.codes {rel!r} must be a path relative to the repository root, inside it")
    return REPO / rel


#: the tables' copies on each device: (id(id_depth), device) -> (id_depth, copy). The entry holds id_depth itself, so no
#: other tensor can take its id while the entry lives
_DEV: Dict[tuple, tuple] = {}


def key(id_depth: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """(B, L) long: the table's depth index (0..n-1) of each position's input code, -1 where the input is not an image
    code (its position keeps the random router's own draw)."""
    if tuple(id_depth.shape) != (N_IDS,):
        raise ValueError(f"a code table's depth index over {N_IDS} ids, got {tuple(id_depth.shape)}")
    ids = input_ids.long()
    if int(ids.min()) < 0:
        raise ValueError("negative input ids")
    k = (id(id_depth), str(ids.device))
    hit = _DEV.get(k)
    if hit is None or hit[0] is not id_depth:
        hit = _DEV[k] = (id_depth, id_depth.long().to(ids.device))
    lut = hit[1]
    return torch.where(ids < N_IDS, lut[ids.clamp(max=N_IDS - 1)], torch.full_like(ids, -1))


def shares(depths: Dict[str, np.ndarray], counts: Dict[str, np.ndarray], n: int) -> Dict[str, list]:
    """Each modality's depth shares (1..n) under the given counts (the train split's, or any other)."""
    out = {}
    for m in MODALITIES:
        c = np.asarray(counts[m], dtype=np.float64)
        d = np.asarray(depths[m])
        out[m] = [float(c[d == k].sum() / c.sum()) for k in range(1, n + 1)]
    return out


# ------------------------------------------------------------------------------------------------------------- the CLI
def _stored_inputs(load_json: str, load_key: str, counts_npz: str):
    lj = Path(load_json).read_bytes()
    ctx = json.loads(lj)["context"]
    load = {m: [float(x) for x in ctx[m]["own_shares"][load_key]] for m in MODALITIES}
    cz = Path(counts_npz).read_bytes()
    z = np.load(counts_npz)
    counts = {m: np.asarray(z[m], dtype=np.int64) for m in MODALITIES}
    prov = {"load_source": {"path": str(load_json), "sha256": sha256_bytes(lj), "key": f"context.<m>.own_shares.{load_key}"},
            "counts": {"path": str(counts_npz), "sha256": sha256_bytes(cz),
                       "tokens": {m: int(counts[m].sum()) for m in MODALITIES}}}
    return load, counts, prov


def build_from_stored(seed: int, load_key: str, order: str = "random", load_json: str = LOAD_JSON,
                      counts_npz: str = COUNTS_NPZ, base_seed: Optional[int] = None) -> dict:
    """The CT (order random, seed [20261222, k]) or F (order frequent, seed [20261223, k]) table of mor-codetable's
    design, from the stored load and counts."""
    if base_seed is None:
        base_seed = 20261222 if order == "random" else 20261223
    load, counts, prov = _stored_inputs(load_json, load_key, counts_npz)
    return build(load, counts, [base_seed, int(seed)], 3, order, prov)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--seed", type=int, required=True, help="the run's seed k (42 or 43)")
    b.add_argument("--load-key", required=True, help="whose E1 load: A42 or A43")
    b.add_argument("--order", default="random", choices=ORDERS)
    b.add_argument("--load-json", default=LOAD_JSON)
    b.add_argument("--counts", default=COUNTS_NPZ)
    b.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("path")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        t = build_from_stored(a.seed, a.load_key, a.order, a.load_json, a.counts)
        h = write(a.out, t)
        print(f"{a.out}: sha256 {h}")
        for m in MODALITIES:
            print(f"  {m:6s} load {[round(x, 6) for x in t['build']['load'][m]]} realised "
                  f"{[round(x, 6) for x in t['build']['realised'][m]]} bound {[round(x, 6) for x in t['build']['bound'][m]]}")
        return 0
    raw = Path(a.path).read_bytes()
    doc = json.loads(raw)
    bd = doc["build"]
    k = int(bd["seed"][1])
    key_ = bd["load_source"]["key"].rsplit(".", 1)[-1]
    t = build_from_stored(k, key_, doc["order"], bd["load_source"]["path"], bd["counts"]["path"], int(bd["seed"][0]))
    same = dumps(t).encode() == raw
    print(f"{a.path}: rebuilt {'byte for byte' if same else 'DIFFERS'} (sha256 {sha256_bytes(raw)})")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
