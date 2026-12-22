#!/usr/bin/env python
"""Gate for HXNP-C (Paper C MoR analyses plan 6.1.4.13): eo/train/continue_run.py on the two HXNP runs' real saves. CPU.
Every check passes on the clean copy, and each control breaks one thing and must fail in exactly the check that owns it.

    CUDA_VISIBLE_DEVICES= python eo/scripts/verify_continue_run.py --seed 42 --src <pulled run dir> --work <scratch dir> \\
        --hx0-state <HX0-s42's own checkpoint-1320/compute_target.json> --out <json>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eo/scripts"))

from eo.train import continue_run as C  # noqa: E402

STEP = 1320


def clone(d: Path, to: Path) -> Path:
    """The copy again, large files hard-linked (a control replaces a file, never writes into it)."""
    if to.exists():
        shutil.rmtree(to)
    shutil.copytree(d, to, copy_function=os.link)
    return to


def replace(p: Path, data: bytes):
    p.unlink()
    p.write_bytes(data)


def main() -> int:
    ap = argparse.ArgumentParser()
    for f in ("--src", "--work", "--hx0-state", "--out"):
        ap.add_argument(f, type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True, choices=(42, 43))
    a = ap.parse_args()
    import verify_mor_mx as V
    V._env()
    cfg = "eo_mor_mx/hxnp_mx" + ("" if a.seed == 42 else "_s43")
    hx0 = "eo_mor_mx/hx0_mx" + ("" if a.seed == 42 else "_s43")
    other = "eo_mor_mx/hxnp_mx" + ("_s43" if a.seed == 42 else "")
    d = a.work / f"nc{a.seed}"
    if d.exists():
        raise SystemExit(f"{d} exists: name a fresh --work")
    C.make(a.src, STEP, d)
    # the data settings once per config (the overrides below are schedule keys, which the data does not read). The runs'
    # records hold lts4's paths: this machine's settings must equal the record but for the site's paths (warm_start's
    # rule), and then the record stands in for them; in the pod `check` builds them itself under the launch's overrides
    from eo.train import warm_start as WS
    rec = json.loads((a.src / "temporal_data.json").read_text())
    sets, out = {}, {}
    for c in (cfg, hx0, other):
        s = C.data_settings(V._compose(c))
        site, rest = WS.site_only_changes(rec, s)
        sets[c] = s if rest else rec
        out[f"data of {c}"] = {"site_paths": len(site), "other_changes": rest[:4]}
        print("DATA   ", c, len(site), "site paths,", len(rest), "other changes")
    ok_data = sets[cfg] is rec and sets[other] is not rec
    out["clean"] = C.check(a.src, STEP, d, cfg, settings=sets[cfg])
    ok = ok_data and all(r["ok"] for r in out["clean"])
    for r in out["clean"]:
        print("CHECK  ", r["ok"], r["check"], json.dumps(r["detail"])[:260])
    ctl = {}

    def control(name, owner, dest=d, config=cfg, ov=(), only=True):
        nonlocal ok
        f = [r for r in C.check(a.src, STEP, dest, config, ov, sets[config]) if not r["ok"]]
        fails = [r["check"].split("_")[0] for r in f]
        good = owner in fails and (not only or fails == [owner])
        ok &= good
        why = next((r["detail"]["error"] for r in f if r["check"].startswith(owner)), None)
        ctl[name] = {"fails": fails, "expected": owner, "as_expected": good, "why": why}
        print("CONTROL", "fails as it must" if good else "WRONG", name, fails, str(why)[:170])

    ck = f"checkpoint-{STEP}"
    # the price: HX0's own state at 1320 (a real one, not 0), a price of 1e-12 on one line, HX0's config
    t = clone(d, a.work / "c1")
    replace(t / ck / "compute_target.json", a.hx0_state.read_bytes())
    control("HX0's own price state at 1320", "CR2", t, only=False)
    t = clone(d, a.work / "c2")
    ls = (t / C.DEPTH).read_text().splitlines()
    r = json.loads(ls[100]); r["ct"]["price"] = 1e-12; ls[100] = json.dumps(r)
    replace(t / C.DEPTH, ("\n".join(ls) + "\n").encode())
    control("a price of 1e-12 on one line", "CR2", t, only=False)
    control("HX0's config (the price controller on)", "CR2", config=hx0, only=False)
    # the schedule
    control("still stopping at 1390", "CR3", ov=["stop_steps=1390"])
    control("a learning rate of 0.0031", "CR3", ov=["learning_rate=0.0031"])
    control("a decay of 331 updates (equal until the anneal)", "CR3", ov=["lr_scheduler_kwargs.num_decay_steps=331"])
    # the files, and the other seed
    t = clone(d, a.work / "c3")
    replace(t / ck / "optimizer.pt", (d / ck / "optimizer.pt").read_bytes() + b"\0")
    control("one byte more in optimizer.pt", "CR1", t)
    t = clone(d, a.work / "c4")
    replace(t / C.DEPTH, (a.src / C.DEPTH).read_bytes())
    control("the depth log not cut at 1320", "CR1", t)
    control("the other seed's config", "CR4", config=other)
    for c in ("c1", "c2", "c3", "c4"):
        shutil.rmtree(a.work / c)
    out["controls"] = ctl
    # make refuses an existing directory
    try:
        C.make(a.src, STEP, d)
        ok, out["refuses_existing"] = False, False
    except ValueError:
        out["refuses_existing"] = True
    out["pass"] = ok
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print("GATE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
