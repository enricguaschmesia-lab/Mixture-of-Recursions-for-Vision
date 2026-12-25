#!/usr/bin/env python
"""MM-5B's 5% token root with the image codes of a fine-tuned S2L2A tokenizer (`mor` env, one card).

    python s2_tokenizer_encode.py --seed 42 --root /data/enric/data/mm5b_r5_new42 --expect-gpu "TITAN V"     resumable
    ... --upright     only the upright training and selection crops (11,904 of 86,105): what the measures without training need; no test crop
    ... --released --upright --limit 2048 --root <scratch>         the gate K9

The image stage is mm5b_root.cmd_s2, unchanged (offset, no-data, bands, batch of 32, one card), with the fine-tuned weights in the tokenizer it
builds; --upright only hides the other crops from it, so a later run without it goes on where this one ended. Maps, empty cells and indexes are links to S''s root. The fine-tuned weights are those the running test kept (S2FT_CODE's `tuned`).
K9  the released weights through this file give S''s stored codes, >= 99.9% of them (batches are cut at other places, so not all); control: another crop's codes.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/enric/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
CODE = Path(os.environ.get("S2FT_CODE", "/data/enric/reports/paper_c/s2_tokenizer/ft/code"))      # the test's frozen code
SRC = Path("/data/enric/data/mm5b_r5/mm5b/tok")
S2 = "S2L2A_tok224"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True), ap.add_argument("--expect-gpu", required=True)
    ap.add_argument("--seed", type=int, choices=(42, 43)), ap.add_argument("--released", action="store_true")
    ap.add_argument("--upright", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.released == (a.seed is not None) or (a.released and not a.limit):
        ap.error("one of --seed, or --released with --limit")
    dst = Path(a.root) / "mm5b" / "tok"
    if SRC in (dst, dst.resolve()) or dst.resolve().is_relative_to(SRC.resolve()):
        raise SystemExit("S''s root is read only")
    (dst / S2).mkdir(parents=True, exist_ok=True)
    for p in SRC.iterdir():
        if p.name != S2 and not (dst / p.name).exists():
            (dst / p.name).symlink_to(p)
    sys.path[:0] = [str(CODE), str(CODE / "eo"), str(CODE / "eo" / "experiments" / "paper_c")]
    sys.path.insert(1, str(CODE / "eo" / "scripts"))
    import s2_tokenizer_ft as FT
    import mm5b_root as MR
    from eo.terramesh_tok import tokenizers as T
    who = {"weights": "released"}
    if not a.released:
        build = T.build

        def tuned(mod, device):
            assert mod == "S2L2A"
            T.build = build                                                # FT.tuned builds the released tokenizer first
            tok, _, h = FT.tuned("new", a.seed, device)
            who.update(weights=f"fine-tuned, new codes, seed {a.seed}", best_sha256=h)
            return tok.eval()
        T.build = tuned
    stamp = dst / S2 / "weights.json"
    MR.TOK = dst
    if a.upright:
        class Upright(pd.DataFrame):                                       # cmd_s2 takes inputs[~present]: leave the other crops out of that choice only
            @property
            def _constructor(self):
                return pd.DataFrame

            def __getitem__(self, k):
                got = super().__getitem__(k)
                return got[(got.k == 0) & got.split.isin(["train", "val"])] if isinstance(k, np.ndarray) and k.dtype == bool else got
        load = MR.load_index

        def index():
            v, i = load()
            return v, Upright(i)
        MR.load_index = index
    MR.cmd_s2(argparse.Namespace(expect_gpu=a.expect_gpu, limit=a.limit))
    if stamp.exists() and json.loads(stamp.read_text()) != who:
        raise SystemExit(f"{dst} holds codes of other weights: {stamp.read_text()}")
    stamp.write_text(json.dumps(who))
    m = json.loads((dst / S2 / "metadata.json").read_text())
    m.update(who, encode_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (dst / S2 / "metadata.json").write_text(json.dumps(m, indent=1))
    new, old, have = np.load(dst / S2 / "tokens.npy", mmap_mode="r"), np.load(SRC / S2 / "tokens.npy", mmap_mode="r"), np.load(dst / S2 / "present.npy")
    w = np.flatnonzero(have)
    same, ctrl = float((new[w] == old[w]).mean()), float((new[w] == old[(w + 8) % 80928]).mean())
    print(json.dumps({"rows": len(w), "equal_to_released": same, "control_next_crop": ctrl, **who}))
    if a.released:
        ok = same >= .999 and ctrl < .5
        (dst / "K9.json").write_text(json.dumps({"ok": ok, "equal": same, "control": ctrl, "rows": len(w), "encode_sha256": m["encode_sha256"], "gpu": m["gpu"]}))
        print("K9", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
