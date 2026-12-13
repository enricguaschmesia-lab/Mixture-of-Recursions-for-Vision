#!/usr/bin/env python
"""Paper C, cross-task consistency, Step 4's build step 7 on another machine: consistency_step4.py's `gen`, run
unchanged on that machine's checked copies of its inputs, as c1u_u2_read.py runs N6's read on another root.

consistency_step4.py names its inputs in module constants (ROOT and TOK, MM-5B's token root; RUNS and MODELS, the
checkpoints). This loads it by path, refuses it unless it is the gated file (its sha256 below), sets those constants
from the environment and the site's layout, and calls its main(). Nothing else changes. Its CPU gates are the
workstation's own records, copied into STEP7_OUT/gate, and generation still refuses weights whose sha256 differs from
gate G1's: the checkpoints are named here, so the script's --ckpt and --init-from (which skip that check) are refused.

    STEP7_OUT        the site's report root: gate/{P1,P2,P3,P4,G1}.json (the workstation's records) and gen/
    STEP7_SITE_DATA  the folder holding mm5b/tok (lts4: $MOR_EO_RCP/a2_seg)
    STEP7_SITE_RUNS  the runs root holding SITE_CKPT and SITE_INIT (lts4: $MOR_EO_RCP/runs/pretrain)
    python consistency_step4_site.py gen --model M --path P --expect-gpu A100 --precision bf16 --batch 256 [...]

It also refuses to resume a unit whose metadata.json records a cache gate (G2) that did not pass: the script itself
would resume such a unit without running the gate again. Such a unit is never decoded (cmd_decode refuses it), so this
only keeps a card from generating codes that can never be read. The commit is read from the checkout's .git/HEAD,
because the pods have no git of their own.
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
SCRIPT = HERE / "consistency_step4.py"
SCRIPT_SHA256 = "73a802ef4433b8bf62a84cab4ea18668cdcc04511fc1bc3ef15275f16d5063d6"   # the file the gates passed on
#: model -> its checkpoint under STEP7_SITE_RUNS (lts4's layout: train_eo.sh's run folders)
SITE_CKPT = {
    "hfull42": "phase3/hfull_s42_20261212_1514/checkpoint-4703",
    "hfull43": "phase3/hfull_s43_20261212_1514/checkpoint-4703",
    "s42": "a2_seg/mm5bs_s42_20261212_1020/checkpoint-5280",
    "s43": "a2_seg/mm5bs_s43_20261212_1020/checkpoint-6435",
}
SITE_INIT = "a2_seg/base/b10cltrxnct_n6_ext_map_c_ckpt23680"           # S's base (finetune.init_from)


def head_commit(repo: Path) -> str:
    """The checkout's commit from .git/HEAD (a detached checkout holds the commit itself)."""
    head = (repo / ".git" / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        head = (repo / ".git" / head[5:]).read_text().strip()
    if len(head) != 40 or any(c not in "0123456789abcdef" for c in head):
        raise SystemExit(f"{repo}/.git/HEAD does not name a commit: {head!r}")
    return head


def load(env: dict):
    """consistency_step4 as a module, its constants set for the site. Returns the module."""
    out, data, runs = (env.get(k) for k in ("STEP7_OUT", "STEP7_SITE_DATA", "STEP7_SITE_RUNS"))
    if not (out and data and runs):
        raise SystemExit("set STEP7_OUT, STEP7_SITE_DATA and STEP7_SITE_RUNS")
    sha = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
    if sha != SCRIPT_SHA256:
        raise SystemExit(f"{SCRIPT} is not the gated file: sha256 {sha[:12]}, not {SCRIPT_SHA256[:12]}")
    spec = importlib.util.spec_from_file_location("consistency_step4", SCRIPT)
    C = importlib.util.module_from_spec(spec)
    sys.modules["consistency_step4"] = C
    spec.loader.exec_module(C)
    if C.OUT != Path(out):
        raise SystemExit(f"the script reads STEP7_OUT as {C.OUT}, not {out}")
    if set(SITE_CKPT) != set(C.MODELS):
        raise SystemExit("the site's checkpoints do not name the script's models")
    C.ROOT = Path(data)
    C.TOK = C.ROOT / "mm5b" / "tok"
    C.RUNS = Path(runs)
    for tag, rel in SITE_CKPT.items():
        C.MODELS[tag]["ckpt"] = C.RUNS / rel
        if "init_from" in C.MODELS[tag]:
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
    a, _ = ap.parse_known_args(argv[1:])
    C = load(env)
    meta_f = C.base_dir(a.smoke) / "gen" / a.model / a.path / "metadata.json"
    if meta_f.exists() and json.loads(meta_f.read_text()).get("cache_ok") is not True:
        raise SystemExit(f"{meta_f.parent}: its cache gate (G2) did not pass; a failed gate is never resumed")
    sys.argv = [str(SCRIPT)] + argv
    return C.main()


if __name__ == "__main__":
    sys.exit(main())
