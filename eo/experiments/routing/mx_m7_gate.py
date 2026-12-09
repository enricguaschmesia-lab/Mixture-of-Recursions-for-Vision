"""P0 M7's checks in one command (docs/plans/mor_task_mixture.md, M7; called by eo/scripts/verify_mor_mx.py as MX7).

The criteria (paper_b_criteria.py) and B3's landscape (b0_landscape.py) read the MoR task mixture's depth shares over
the NINE primary slots of eo/routing/mx_classes.py, and still reproduce arm A's stored five-slot readings byte for byte:

  criteria    paper_b_criteria --self-test-mx: the nine slots read back and pool as mx_classes.shares_by_slot; C1 on a
              run against itself and on two draws passes, the nine labels shifted fails; C2 on a constant run is
              stable, a slot moved 0.6 passes is unstable; a mixture file in the cell's mode and a cell file in the
              mixture's mode are refused; ben1's S2L2A stays out of the S2L2A slot (pooling every stream moves it).
  cell        paper_b_criteria --self-test (the cell's own controls), unchanged.
  landscape   b0_landscape --self-test-mx: distinct slot curves measurable, identical ones not; the equal-compute flag;
              a five-slot file refused; the k-slot span equal to the direct five-slot one.
  stored      arm A's criteria (A.txt, A.json) re-read into a scratch folder, byte for byte; the a10crb3trnc
              landscape read (read.txt byte for byte, read.json equal but for settings.out, the folder it was written to).

Prints a JSON summary [{name, ok, detail}] and exits 0 iff every check holds (each control failing as it must).
CPU only, in .venv:  CUDA_VISIBLE_DEVICES= .venv/bin/python eo/experiments/routing/mx_m7_gate.py [--tmp DIR]
"""
from __future__ import annotations

import argparse
import contextlib
import filecmp
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import paper_b_criteria as P  # noqa: E402
import b0_landscape as BL  # noqa: E402

CRIT_STORED = Path("/data/enric/reports/b1/criteria")
LAND_STORED = Path("/data/enric/reports/wave1/landscape/a10crb3trnc")
LAND_ARGS = ["read", "--tag", "a10crb3trnc", "--depths", "3", "--forced", "titanv", "--comparators", "none",
             "--tables", "uniform,worst", "--checkpoints", "1980,2310,2640,2970,3300", "--table-checkpoints",
             "1980,3300"]


def _quiet(fn, *a):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            r = fn(*a)
    except SystemExit as e:
        r = e.code if isinstance(e.code, int) else 1
    return r, buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tmp", default="/data/enric/tmp/mor_mx/m7/gate")
    a = ap.parse_args()
    tmp = Path(a.tmp)
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    res = []

    def rec(name, ok, detail):
        res.append({"name": name, "ok": bool(ok), "detail": detail})

    # criteria on the mixture
    r, out = _quiet(P.self_test_mx, tmp / "criteria_mx")
    try:
        sub = json.loads(out[out.rindex('{\n "m7_self_test"'):])["checks"]
    except ValueError:
        sub = []
    res += [dict(c, name="criteria: " + c["name"]) for c in sub]
    rec("criteria: --self-test-mx exits 0", r == 0 and bool(sub), f"exit {r}, {len(sub)} checks")
    # the cell's own self-test
    r, out = _quiet(P.self_test)
    rec("criteria: the cell's --self-test still passes", r == 0, out.strip().splitlines()[-1][:160] if out else "")
    # landscape on the mixture
    r, out = _quiet(BL.self_test_mx, tmp / "landscape_mx")
    res += [dict(c, name="landscape: " + c["name"]) for c in (r if isinstance(r, list) else [])]
    rec("landscape: --self-test-mx ran", isinstance(r, list) and len(r) > 0, f"{len(r) if isinstance(r, list) else r}")
    # arm A's stored criteria, byte for byte
    d = tmp / "criteria_A"
    r, _ = _quiet(P.read_arm, "A", d)
    same = {f: (d / f).exists() and filecmp.cmp(d / f, CRIT_STORED / f, shallow=False) for f in ("A.txt", "A.json")}
    rec("stored: arm A's criteria reading reproduces byte for byte", r == 0 and all(same.values()),
        f"exit {r}; " + ", ".join(f"{f} {'identical' if v else 'DIFFERS'}" for f, v in same.items()))
    flip = d / "A_flipped.json"
    raw = bytearray((d / "A.json").read_bytes()) if (d / "A.json").exists() else bytearray(b"x")
    raw[len(raw) // 2] ^= 1
    flip.write_bytes(bytes(raw))
    rec("stored control: one bit flipped in the re-read A.json fails the comparison",
        not filecmp.cmp(flip, CRIT_STORED / "A.json", shallow=False), "differs, as it must")
    # the a10crb3trnc landscape read
    d = tmp / "landscape_a10crb3trnc"
    d.mkdir()
    for f in ("perrow.npz", "perrow.json"):
        shutil.copy2(LAND_STORED / f, d / f)
    shutil.copytree(LAND_STORED / "specs", d / "specs")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, str(HERE / "b0_landscape.py"), *LAND_ARGS, "--out", str(d), "--units",
                        str(LAND_STORED), "--arm-eval-root", str(LAND_STORED)], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    txt = (d / "read.txt").exists() and filecmp.cmp(d / "read.txt", LAND_STORED / "read.txt", shallow=False)
    js = js_ctl = False
    if (d / "read.json").exists():
        x, y = json.loads((d / "read.json").read_text()), json.loads((LAND_STORED / "read.json").read_text())
        out_ok = x.get("settings", {}).pop("out", None) == str(d)
        y.get("settings", {}).pop("out", None)
        js = out_ok and x == y
        x["settings"]["tag"] = "control"
        js_ctl = x != y
    rec("stored control: the landscape read.json with one field changed fails the comparison", js_ctl,
        "settings.tag changed: differs, as it must")
    rec("stored: the a10crb3trnc landscape read reproduces (read.txt byte for byte, read.json but settings.out)",
        p.returncode == 0 and txt and js, f"exit {p.returncode}; read.txt {'identical' if txt else 'DIFFERS'}; "
                                          f"read.json {'equal but for settings.out' if js else 'DIFFERS'}")
    ok = all(c["ok"] for c in res)
    print(json.dumps({"m7": "passed" if ok else "FAILED", "n_checks": len(res), "checks": res}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
