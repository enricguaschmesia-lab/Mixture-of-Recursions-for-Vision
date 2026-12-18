#!/usr/bin/env python
"""Paper C, cross-task consistency, Step 6's 6.4 (MM-5B's accuracy) on another machine: consistency_step6_read.py's
`gen`, run unchanged on that machine's checked copies of its inputs. Step 7's consistency_step4_site.py with step 6's
script, models and roots.

consistency_step6_read.py names its inputs in module constants (ROOT and TOK, MM-5B's 5% token root; RUNS and MODELS,
the checkpoints). This loads it by path, refuses it unless it is the gated file (its sha256 below), sets those constants
from the environment and the site's layout, and calls its main(). Nothing else changes. Its CPU gates are the
workstation's own records, copied into STEP6_READ_OUT/gate, and generation still refuses a model whose G1 entry did not
pass on this file, and weights whose sha256 differs from that entry: the checkpoints are named here (S's saves; S''s,
the save its run selected, read from the site's copy of the run's selected_checkpoint.txt), so the script's --ckpt and
--init-from (which skip that check) are refused.

    STEP6_READ_OUT   the site's report root: gate/{P1,P2,P3,P4,G1}.json (the workstation's records) and gen/
    STEP6_SITE_DATA  the folder holding mm5b/tok: the 5% root (lts4: $MOR_EO_RCP/a2_seg_r5)
    STEP6_SITE_RUNS  the runs root holding the checkpoints and S's base (lts4: $MOR_EO_RCP/runs/pretrain)
    STEP6_SITE_G4=1  gate G4's run only: STEP6_SITE_DATA names the 60% root (lts4: $MOR_EO_RCP/a2_seg), and only
                     `gen --model s42 --path dir3 --max-minutes M` runs (chunk 0, compared with step 7's)
    python consistency_step6_site.py gen --model M --path P --expect-gpu A100 --precision bf16 --batch 256 [...]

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
SCRIPT = HERE / "consistency_step6_read.py"
SCRIPT_SHA256 = "c5fa33260c472d86cf4fae9d5a4710691027b39f14794d345eefdcfcb37344e3"   # the file the gates passed on
#: S's saves under STEP6_SITE_RUNS (lts4's layout: train_eo.sh's run folders), as step 7's wrapper names them
SITE_CKPT = {
    "s42": "a2_seg/mm5bs_s42_20261212_1020/checkpoint-5280",
    "s43": "a2_seg/mm5bs_s43_20261212_1020/checkpoint-6435",
}
SITE_INIT = "a2_seg/base/b10cltrxnct_n6_ext_map_c_ckpt23680"           # S's and S''s base (finetune.init_from)


def head_commit(repo: Path) -> str:
    """The checkout's commit from .git/HEAD (a detached checkout holds the commit itself)."""
    head = (repo / ".git" / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        head = (repo / ".git" / head[5:]).read_text().strip()
    if len(head) != 40 or any(c not in "0123456789abcdef" for c in head):
        raise SystemExit(f"{repo}/.git/HEAD does not name a commit: {head!r}")
    return head


def load(env: dict):
    """consistency_step6_read as a module, its constants set for the site. Returns the module."""
    out, data, runs = (env.get(k) for k in ("STEP6_READ_OUT", "STEP6_SITE_DATA", "STEP6_SITE_RUNS"))
    if not (out and data and runs):
        raise SystemExit("set STEP6_READ_OUT, STEP6_SITE_DATA and STEP6_SITE_RUNS")
    sha = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    if sha != SCRIPT_SHA256:
        raise SystemExit(f"{SCRIPT} is not the gated file: sha256 {sha[:12]}, not {SCRIPT_SHA256[:12]}")
    spec = importlib.util.spec_from_file_location("consistency_step6_read", SCRIPT)
    C = importlib.util.module_from_spec(spec)
    sys.modules["consistency_step6_read"] = C
    spec.loader.exec_module(C)
    if C.OUT != Path(out):
        raise SystemExit(f"the script reads STEP6_READ_OUT as {C.OUT}, not {out}")
    if set(SITE_CKPT) | set(C.SPRIME) != set(C.MODELS):
        raise SystemExit("the site's checkpoints do not name the script's models")
    C.ROOT = Path(data)
    C.TOK = C.ROOT / "mm5b" / "tok"
    C.RUNS = Path(runs)
    for tag in C.MODELS:
        if tag in SITE_CKPT:
            C.MODELS[tag]["ckpt"] = C.RUNS / SITE_CKPT[tag]
        else:                                                   # S': the save the run selected, on the site
            C.MODELS[tag]["run"] = C.RUNS / C.S5_RUNS[C.MODELS[tag]["seed"]]
            C.MODELS[tag]["ckpt"] = C.selected_save(C.MODELS[tag]["run"])
        C.MODELS[tag]["init_from"] = C.RUNS / SITE_INIT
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
    ap.add_argument("--max-minutes", type=float, default=0.0)
    a, _ = ap.parse_known_args(argv[1:])
    C = load(env)
    g4 = env.get("STEP6_SITE_G4") == "1"
    n = len(C.test_views())                                     # 3,389 on the 5% root, 1,953 on the 60% root
    if g4 and not (n == 1953 and a.model == "s42" and a.path == "dir3" and a.max_minutes > 0 and not a.smoke):
        raise SystemExit("G4's run is `gen --model s42 --path dir3 --max-minutes M` on the 60% root, nothing else")
    if not g4 and n != 3389:
        raise SystemExit(f"STEP6_SITE_DATA holds {n} test crops, not the 5% root's 3,389 (G4's run sets STEP6_SITE_G4=1)")
    meta_f = C.base_dir(a.smoke) / "gen" / a.model / a.path / "metadata.json"
    if meta_f.exists() and json.loads(meta_f.read_text()).get("cache_ok") is not True:
        raise SystemExit(f"{meta_f.parent}: its cache gate (G2) did not pass; a failed gate is never resumed")
    sys.argv = [str(SCRIPT)] + argv
    return C.main()


if __name__ == "__main__":
    sys.exit(main())
