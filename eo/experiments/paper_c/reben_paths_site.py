#!/usr/bin/env python
"""Paper C, cross-task consistency, Step 5's 5.5 (reBEN) on another machine: reben_paths.py's `gen`, run unchanged on
that machine's checked copies of its inputs. Step 7's consistency_step4_site.py with 5.5's script, models and root.

reben_paths.py names its inputs in module constants (ROOT and TOK, the folder holding reBEN's token root and the root;
RUNS, BASE and MODELS, the checkpoints and their base). This loads it by path, refuses it unless it is the gated file (its
sha256 below), sets those constants from the environment and the site's layout, and calls its main(). Nothing else
changes. Its CPU gates are the workstation's own records, copied into REBEN_PATHS_OUT/gate, and generation still refuses
a model whose G1 entry did not pass on this file, and weights whose sha256 differs from that entry: the checkpoints are
named here (the saves each run selected, 5.4), so the script's --ckpt and --init-from (which skip that check) are refused.

    REBEN_PATHS_OUT   the site's report root: gate/{P1,P2,P3,P4,G1}.json (the workstation's records) and gen/
    REBEN_SITE_DATA   the folder holding reben_hier/tok (lts4: $MOR_EO_RCP/a2_seg, seg.root of 5.4's training)
    REBEN_SITE_RUNS   the runs root holding the checkpoints and their base (lts4: $MOR_EO_RCP/runs/pretrain)
    python reben_paths_site.py gen --model M --path P --expect-gpu A100 --precision bf16 --batch 256 [...]

It also refuses to resume a unit whose metadata.json records a cache gate (G2) that did not pass, as step 7's wrapper
does. The commit is read from the checkout's .git/HEAD, because the pods have no git of their own.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "reben_paths.py"
SCRIPT_SHA256 = "95afd198a1a002e5d6701f329c4278531be07d9010ba4bd5b1756955054db71e"   # the file the gates passed on
#: the saves each run selected on val (5.4), under REBEN_SITE_RUNS (lts4's layout: train_eo.sh's run folders)
SITE_CKPT = {
    "s42": "a2_seg/rebens_s42_20261217_2146/checkpoint-14375",
    "s43": "a2_seg/rebens_s43_20261217_2146/checkpoint-20000",
}
SITE_INIT = "a2_seg/base/b10cltrxnct_n6_ext_map_c_ckpt23680"           # the specialist's base (finetune.init_from)


def head_commit(repo: Path) -> str:
    """The checkout's commit from .git/HEAD (a detached checkout holds the commit itself)."""
    head = (repo / ".git" / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        head = (repo / ".git" / head[5:]).read_text().strip()
    if len(head) != 40 or any(c not in "0123456789abcdef" for c in head):
        raise SystemExit(f"{repo}/.git/HEAD does not name a commit: {head!r}")
    return head


def load(env: dict):
    """reben_paths as a module, its constants set for the site. Returns the module."""
    out, data, runs = (env.get(k) for k in ("REBEN_PATHS_OUT", "REBEN_SITE_DATA", "REBEN_SITE_RUNS"))
    if not (out and data and runs):
        raise SystemExit("set REBEN_PATHS_OUT, REBEN_SITE_DATA and REBEN_SITE_RUNS")
    sha = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    if sha != SCRIPT_SHA256:
        raise SystemExit(f"{SCRIPT} is not the gated file: sha256 {sha[:12]}, not {SCRIPT_SHA256[:12]}")
    spec = importlib.util.spec_from_file_location("reben_paths", SCRIPT)
    C = importlib.util.module_from_spec(spec)
    sys.modules["reben_paths"] = C
    spec.loader.exec_module(C)
    if C.OUT != Path(out):
        raise SystemExit(f"the script reads REBEN_PATHS_OUT as {C.OUT}, not {out}")
    if set(SITE_CKPT) != set(C.MODELS):
        raise SystemExit("the site's checkpoints do not name the script's models")
    C.ROOT = Path(data)
    C.TOK = C.ROOT / "reben_hier" / "tok"
    C.RUNS = Path(runs)
    C.BASE = C.RUNS / SITE_INIT
    for tag in C.MODELS:
        C.MODELS[tag]["ckpt"] = C.RUNS / SITE_CKPT[tag]
        C.MODELS[tag]["init_from"] = C.BASE
    commit = head_commit(C.REPO)
    C.fork_commit = lambda: commit[:7]
    return C


def main(argv: list | None = None, env: dict | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    env = dict(os.environ if env is None else env)
    if not argv or argv[0] != "gen":
        raise SystemExit("only `gen` runs on a site; decoding and the read run on the workstation")
    if any(x.split("=")[0] in ("--ckpt", "--init-from") for x in argv):
        raise SystemExit("--ckpt and --init-from are refused on a site: the checkpoints are named here, so G1's check runs")
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--model", required=True)
    ap.add_argument("--path", required=True)
    ap.add_argument("--smoke", action="store_true")
    a, _ = ap.parse_known_args(argv[1:])
    C = load(env)
    n = len(C.test_views())                                     # test_views() also checks k, the tiles and pos
    if n != C.N_TEST:
        raise SystemExit(f"REBEN_SITE_DATA holds {n} test patches, not reBEN's {C.N_TEST}")
    meta_f = C.base_dir(a.smoke) / "gen" / a.model / a.path / "metadata.json"
    if meta_f.exists() and json.loads(meta_f.read_text()).get("cache_ok") is not True:
        raise SystemExit(f"{meta_f.parent}: its cache gate (G2) did not pass; a failed gate is never resumed")
    sys.argv = [str(SCRIPT)] + argv
    return C.main()


if __name__ == "__main__":
    sys.exit(main())
