#!/usr/bin/env python
"""Paper C: terramind_ft_among_wrong.py's count on reBEN's stored test maps: when a network gets the finest class (L3) wrong, how often do its
broader classes contradict it? CPU, `mor` env. The counts, the words and their conditions are that script's, unchanged; new here are reBEN's maps,
tree and tiles, and one sample of our level-by-level maps beside the sequence's.

  P  TerraMind-B, three heads, from pixels       N  the same, from the stored tokens       O  our decoder under N's recipe, three heads
  S  our decoder trained and written our own way: level by level and in sequence, one sample (the mean over 8) and the vote of 8

    stored                    P, N and S, whose accuracy and agreement were read before: described only. P against N is the control: one design,
                              two accuracies, so a fair count finds no difference
    count --o RUN RUN [...]   the same counts with O, from same_reben/
    read  --o RUN RUN [...]   the statements fixed beforehand (plan, Section 21)
    test                      that script's own test on reBEN's tree and tiles, and that the stored shares among all wrong pixels come out again
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np                                                                    # noqa: E402
import terramind_ft_read_reben as RR                                                  # noqa: E402

RR.install()                                                                          # before the next line, which takes the reader as it finds it
import terramind_ft_among_wrong as AW                                                 # noqa: E402

RD, R, TF, SEEDS, SAVES = AW.RD, AW.R, AW.TF, AW.SEEDS, AW.SAVES
AW.STORED = "reben_tokens_all_upernet_lr2e-05_f10d4_s{}"
PIXELS = "reben_pixels_all_upernet_lr2e-05_f10d4_s{}"
OUT = AW.BASE / "among_wrong_reben"
SECTION_21 = (44.0, 6.1, 0.4)                       # among all wrong pixels, from the readers' own counts: level by level, one sequence, the vote
eight = lambda k: [f"{k}{j}" for j in range(8)]
_sources = AW.sources


def sources(o: list, folder: Path) -> tuple:
    X, S = _sources(o, folder)
    for s in SEEDS:
        w = RD.ways(f"ours_{s}")
        S[s] |= {f"dir{j}": w[f"one_dir_{j}"] for j in range(8)}
    return X, S


AW.sources = sources


def loaded(a, o: list) -> dict:
    z = dict(np.load(a.out / "among_wrong.npz"))
    if str(z["code"]) != AW.CODE or z["o"].tolist() != o:
        raise SystemExit(AW.FAIL + "counted by another version or for other runs")
    old = [float(np.mean([100 * z[f"{k}|-|{s}"][:, 1].sum() / z[f"{k}|-|{s}"][:, 0].sum() for k in ks for s in SEEDS])) for ks in (["apart"], eight("sample"), ["vote"])]
    if [round(x, 1) for x in old] != list(SECTION_21):
        raise SystemExit(AW.FAIL + f"the stored maps' shares do not come out again: {old}")
    return z


def table(z: dict, W, rows: dict) -> list:
    """rows: name -> (keys, save). Each share with its interval over the tiles and its two seeds."""
    own = lambda ks, sv, c: AW.averaged(lambda s: [(z[f"{k}|{sv}|{s}"][:, c + 1], z[f"{k}|{sv}|{s}"][:, c]) for k in ks], W)["x"]
    f = lambda q: f"{q['point']:.1f} [{R.interval(q['reps'])[0]:.1f}, {R.interval(q['reps'])[1]:.1f}] ({' / '.join(f'{x:.1f}' for x in q['seeds'])})"
    lab = lambda ks, sv: float(np.mean([z[f"{k}|{sv}|{s}"][:, 2].sum() for k in ks for s in SEEDS])) / 1e6
    return ["| Seeds 42 / 43 | L3 wrong, millions of pixels | contradicting where L3 is wrong, % | among all wrong pixels, % |", "|---|---|---|---|"] + \
        [f"| {n} | {lab(ks, sv):.1f} | {f(own(ks, sv, 2))} | {f(own(ks, sv, 0))} |" for n, (ks, sv) in rows.items()]


OURS = {"ours, level by level, one sample": (eight("dir"), "-"), "ours, level by level, the vote of 8": (["apart"], "-"), "ours, in sequence, one sample": (eight("sample"), "-"), "ours, in sequence, the vote of 8": (["vote"], "-")}


def cmd_stored(a) -> int:
    o = [PIXELS.format(s) for s in SEEDS]
    if not (a.out / "among_wrong.npz").exists():
        AW.cmd_count(argparse.Namespace(o=o, folder=AW.BASE, out=a.out))
    z, W, out = loaded(a, o), R.boot_weights(RD.SCENES), {}
    own = lambda ks, sv, c: AW.averaged(lambda s: [(z[f"{k}|{sv}|{s}"][:, c + 1], z[f"{k}|{sv}|{s}"][:, c]) for k in ks], W)
    for sv in SAVES:
        pairs = {"control: TerraMind-B from tokens minus from pixels": ((["N"], sv), (["O"], sv)), "one of our sequences minus TerraMind-B from pixels": ((eight("sample"), "-"), (["O"], sv)),
                 "one of our sequences minus TerraMind-B from tokens": ((eight("sample"), "-"), (["N"], sv)), "our vote of 8 minus TerraMind-B from pixels": ((["vote"], "-"), (["O"], sv)),
                 "our own weights, one sample, in sequence minus level by level": ((eight("sample"), "-"), (eight("dir"), "-")), "our own weights, the vote of 8, in sequence minus level by level": ((["vote"], "-"), (["apart"], "-"))}
        out[sv] = {n: {c: RD.compare(own(*x, k), own(*y, k), "x") for c, k in (("where L3 is wrong", 2), ("among all wrong pixels", 0))} for n, (x, y) in pairs.items()}
    md = [f"# When L3 is wrong, how often do the three levels contradict each other? reBEN's stored maps ({TF.now()}; 4,000 test patches, 45 tiles; described only)", ""]
    md += table(z, W, {**{f"TerraMind-B from {n}, {AW.SAVE[sv]} save": ([k], sv) for n, k in (("pixels", "O"), ("our tokens", "N")) for sv in SAVES}, **OURS}) + [""]
    md += [f"- *{n}, {AW.SAVE[sv]} save:* " + "; ".join(f"{c} {AW.size(x)}: {AW.word(x)}" for c, x in q.items()) for sv in SAVES for n, q in out[sv].items() if sv == "score" or "own weights" not in n]
    TF.put(a.out / "stored.json", {"when": TF.now(), "code_sha256": AW.CODE, "differences": out})
    (a.out / "stored.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def cmd_read(a) -> int:
    z, W = loaded(a, a.o), R.boot_weights(RD.SCENES)
    C = {sv: AW.compared(z, sv, W) for sv in SAVES}
    words = AW.statements(C)
    md = [f"# Contradictions among the pixels a network gets wrong, reBEN ({TF.now()}; 4,000 test patches, seeds 42 and 43)", ""] + [f"- **{k}:** {x}" for k, x in words.items()] + [""]
    md += table(z, W, {**{f"{n}, {AW.SAVE[sv]} save": ([k], sv) for n, k in (("N, TerraMind-B, three heads", "N"), ("O, our network, three heads", "O")) for sv in SAVES}, **OURS})
    TF.put(a.out / "among_wrong.json", {"when": TF.now(), "code_sha256": AW.CODE, "o": a.o, "words": words, "differences": C})
    (a.out / "among_wrong.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("stored", "count", "read", "test"))
    ap.add_argument("--o", nargs="+", default=[])
    ap.add_argument("--folder", type=Path, default=AW.BASE / "same_reben")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    a.out = a.out or (OUT if a.cmd in ("stored", "test") else a.folder)
    if a.cmd in ("count", "read") and not set(SEEDS) <= {AW.seed_of(r) for r in a.o}:
        raise SystemExit("O needs both seeds")
    return {"stored": cmd_stored, "count": AW.cmd_count, "read": cmd_read, "test": AW.cmd_test}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
