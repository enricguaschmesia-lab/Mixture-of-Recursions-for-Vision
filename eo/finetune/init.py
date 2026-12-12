"""Init-from-checkpoint for the BEN fine-tunes, and the loader for their checkpoints (`.venv`).

⚠ THIS IS NOT A RESUME (PHASE6_PLAN §4.9). A resume restores optimizer, scheduler and step,
and `preflight.check_resume_checkpoint` refuses a partial model load, which loading across
a vocabulary change would be. Here:
  * the model is BUILT at the extended vocabulary (config `model_config.vocab_size` 87,577,
    asserted against the ben registry at startup);
  * the EXTENDED checkpoint (`eo/scripts/extend_checkpoint.py`) is loaded STRICTLY: no
    unexpected key, and the only missing key allowed is `lm_head.weight` when it is tied;
  * optimizer and scheduler start fresh, by design (HF builds them; nothing is restored);
  * its identity artifact (`extension.json`) must exist and record a passed identity check
    with both controls fired, and the weights must hash to what it recorded.
Then the regime is applied: `full` (everything trains) or `lora` (eo/finetune/lora.py).

A second kind of base (A2 Step 5.2, 2026-11-23): a CONTINUED base, a training checkpoint of a run
that continued from a verified extended base (`pretrain_init` variant `continue`, every parameter
training: A2's R1). It has no `extension.json`; its record is `continued.json`, written by
`write_continued` (CLI eo/scripts/package_continued.py), which holds the base's own extension.json,
the run's pretrain_init.json, the run, step and vocabulary size, and the weights' SHA-256.
`verify_extension` accepts either record, never both.

RESETTING ROWS A RUN NEVER TRAINED (`write_continued(reset_map=)`, Paper C's C1.4, 2026-12-10). In an M arm's table at
85,680 ids, a map row no task wrote is still pushed down by every softmax, so it ends somewhere no extension would put it.
A package can write such rows again as the extension wrote S's (extend.compact_map_rows, over the run's own base rows):
"all" 4,384 map rows of a run that trained no map task (M0), or one held-out task's token (M1-K: BO_MAP_KUROSIWO). Rows
the run's data record says it trained are refused (`untrained_map_rows`). The package's weights then differ from the
checkpoint's in those rows alone, and continued.json records the rule, the rows and both hashes (`row_reset`).

CONTINUING A LoRA FINE-TUNE (`finetune.continue_from`, A2 Step 7.0c, the date curriculum): a kept save of an earlier
LoRA fine-tune OF THE SAME BASE. The base loads and LoRA wraps as always; then the save's adapters and new rows load
over the fresh ones (`continue_lora`). Refused unless the save's run recorded regime lora at the same rank and alpha
from the same base weights (its finetune_init.json), its keys are exactly the wrapped model's, and every frozen tensor
in it equals the base's bit for bit (nothing frozen moved; another base is refused). Optimizer and scheduler start
fresh: it is a new fine-tune that starts where the earlier one ended, not a resume.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch

from eo.finetune import extend as X
from eo.finetune import lora as LR


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _weights(d: Path) -> Path:
    for n in ("model.safetensors", "pytorch_model.bin"):
        if (d / n).exists():
            return d / n
    raise FileNotFoundError(f"no model.safetensors / pytorch_model.bin in {d}")


def _load_state(path: Path) -> Dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path), device="cpu")
    return torch.load(path, map_location="cpu", weights_only=True)


CONTINUED = "continued.json"      # a continued base's record (A2 Step 5.2; write_continued)


def _check_extension_doc(doc: Dict, vocab_size: int, where) -> None:
    """An extension.json's verdict without its weights: identity passed, both controls fired, the vocabulary."""
    if not doc.get("identity", {}).get("passed"):
        raise RuntimeError(f"{where}: identity check did not pass")
    if not (doc.get("control_insert_before_pad", {}).get("fired")
            and doc.get("control_untied_resize", {}).get("fired")):
        raise RuntimeError(f"{where}: a control did not fire, so the identity check proves nothing")
    if int(doc["extension"]["vocab_after"]) != int(vocab_size):
        raise RuntimeError(f"{where}: extended to {doc['extension']['vocab_after']}, "
                           f"config wants {vocab_size}")


def verify_extension(init_dir: Path, vocab_size: int, check_hash: bool = True) -> Dict:
    """The identity artifact's verdict. Raises with the reason if it does not hold.

    A directory with `continued.json` and no `extension.json` is a continued base (verify_continued); its
    returned record carries `kind: "continued"`, `weights_sha256` and `source_checkpoint` like an extension's."""
    ej = init_dir / "extension.json"
    if ej.is_file() and (init_dir / CONTINUED).is_file():
        raise RuntimeError(f"{init_dir} holds both extension.json and {CONTINUED}: which base is it?")
    if not ej.is_file() and (init_dir / CONTINUED).is_file():
        return verify_continued(init_dir, vocab_size, check_hash)
    if not ej.is_file():
        raise RuntimeError(f"{ej} missing: {init_dir} was not produced by extend_checkpoint.py "
                           f"(or its identity check never passed), and has no {CONTINUED} either")
    doc = json.loads(ej.read_text())
    _check_extension_doc(doc, vocab_size, ej)
    wf = init_dir / doc["weights_file"]
    if check_hash and _sha256(wf) != doc["weights_sha256"]:
        raise RuntimeError(f"{wf} does not hash to what extension.json recorded: it changed "
                           f"after the identity check")
    return doc


def verify_continued(init_dir: Path, vocab_size: int, check_hash: bool = True) -> Dict:
    """A continued base's verdict (A2 Step 5.2). Raises with the reason if it does not hold.

    * `continued.json` exists, of kind "continued", version 1, at the config's vocabulary, as is the directory's
      config.json;
    * the base it continued from passed its own identity check (its extension.json, held in the record: identity
      passed, both controls fired) at the SAME vocabulary, so the continuation never resized the table;
    * the run continued from exactly that base: its pretrain_init.json (held in the record) is variant `continue`,
      without LoRA or a frozen body, and names the base's weights hash;
    * the weights hash to what the record holds (`check_hash`).
    The base's path is not checked: it differs between sites, and the hash is the link."""
    cj = init_dir / CONTINUED
    if not cj.is_file():
        raise RuntimeError(f"{cj} missing: {init_dir} is not a packaged continued base "
                           f"(eo/scripts/package_continued.py)")
    doc = json.loads(cj.read_text())
    if doc.get("kind") != "continued" or doc.get("version") != 1:
        raise RuntimeError(f"{cj}: not a continued-base record (kind {doc.get('kind')!r}, "
                           f"version {doc.get('version')!r})")
    if int(doc["vocab_size"]) != int(vocab_size):
        raise RuntimeError(f"{cj}: a base at {doc['vocab_size']} ids, config wants {vocab_size}")
    cfgj = init_dir / "config.json"
    if cfgj.is_file() and int(json.loads(cfgj.read_text()).get("vocab_size", -1)) != int(vocab_size):
        raise RuntimeError(f"{cfgj}: vocab_size {json.loads(cfgj.read_text()).get('vocab_size')}, "
                           f"config wants {vocab_size}")
    base = doc["base"]
    _check_extension_doc(base["extension"], vocab_size, f"{cj}: the base's extension.json")
    if base["extension"]["weights_sha256"] != base["weights_sha256"]:
        raise RuntimeError(f"{cj}: the base's weights hash {base['weights_sha256'][:12]} is not its "
                           f"extension.json's {base['extension']['weights_sha256'][:12]}")
    pi = doc["pretrain_init"]
    if pi.get("variant") != "continue" or pi.get("lora") is not None or pi.get("freeze_body"):
        raise RuntimeError(f"{cj}: the run was not a full continuation (variant {pi.get('variant')!r}, "
                           f"lora {pi.get('lora')!r}, freeze_body {pi.get('freeze_body')!r})")
    if pi.get("conversion_weights_sha256") != base["weights_sha256"]:
        raise RuntimeError(f"{cj}: the run continued from weights {str(pi.get('conversion_weights_sha256'))[:12]}, "
                           f"not the verified base's {base['weights_sha256'][:12]}")
    wf = init_dir / doc["weights_file"]
    if check_hash and _sha256(wf) != doc["weights_sha256"]:
        raise RuntimeError(f"{wf} does not hash to what {CONTINUED} recorded: it changed after packaging")
    return doc


EMBED = "model.embed_tokens.weight"
MAP_TASKS = ("pastis", "cloudsen12", "kurosiwo")       # the M arms' map tasks (eo/data/thread1_mix.py)


def untrained_map_rows(data: Dict, lay) -> set:
    """The compact table's map rows a thread1_mix run never trained, from its data record (temporal_data.json): every
    map row if it trained no map task, else the tokens BO_MAP_<task> of the tasks it did not train. The codes and EO_MAP
    are shared, so one map task trains them."""
    t1 = (data or {}).get("thread1") or {}
    if (data or {}).get("dataset") != "thread1_mix" or not isinstance(t1.get("train_tasks"), bool):
        raise RuntimeError(f"a map row reset needs a thread1_mix run's data record, got dataset "
                           f"{(data or {}).get('dataset')!r}")
    other = sorted(t for t in (t1.get("tasks") or {}) if t1["train_tasks"] and t != "ben" and t not in MAP_TASKS
                   and t not in (t1.get("as_replay") or []))
    if other:   # Paper C consistency, H-full (2026-12-12): a task whose rows this function does not know (mm5b's tag)
        raise RuntimeError(f"the run trained {other}, whose map rows untrained_map_rows does not know (MAP_TASKS "
                           f"{MAP_TASKS}): refused rather than read as untrained")
    trained = [t for t in MAP_TASKS if t1["train_tasks"] and t in (t1.get("tasks") or {})
               and t not in (t1.get("as_replay") or [])]
    if not trained:
        return set(range(lay.base_vocab, lay.total))
    return set(lay.bo_map.values()) - {lay.bo(t) for t in trained}


def map_rows_to_reset(reset_map: str, data: Dict, lay) -> list:
    """The ids `reset_map` names ("all", or a map task for its own token), refused where the run trained one."""
    if reset_map == "all":
        rows = list(range(lay.base_vocab, lay.total))
    elif reset_map in MAP_TASKS:
        rows = [lay.bo(reset_map)]
    else:
        raise ValueError(f"reset_map {reset_map!r}: 'all' or one of {MAP_TASKS}")
    trained = sorted(set(rows) - untrained_map_rows(data, lay))
    if trained:
        raise RuntimeError(f"reset_map {reset_map!r}: the run trained {len(trained)} of these {len(rows)} rows "
                           f"(ids {trained[0]}..{trained[-1]}); only rows no task wrote are reset")
    return rows


def _reset_map_rows(src: Path, dst: Path, rows: Sequence[int], lay) -> Dict:
    """Write `src`'s tensors to `dst` with the table's `rows` as the extension writes them; returns the record."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    if src.suffix != ".safetensors":
        raise RuntimeError(f"{src}: a row reset rewrites a .safetensors checkpoint")
    with safe_open(str(src), framework="pt") as f:
        meta = f.metadata()
    state = _load_state(src)
    table = state[EMBED]
    if table.shape[0] != lay.total:
        raise RuntimeError(f"{src}: a table of {table.shape[0]} rows, not the compact layout's {lay.total}")
    new = X.compact_map_rows(table[: lay.base_vocab], lay)
    ids = torch.as_tensor(list(rows), dtype=torch.long)
    before, after = table[ids].clone(), new[ids - lay.base_vocab]
    table = table.clone()
    table[ids] = after
    save_file({**state, EMBED: table}, str(dst), metadata=meta)
    cos = torch.nn.functional.cosine_similarity(before.float(), after.float(), dim=1)
    return {"ids": [int(ids[0]), int(ids[-1]) + 1], "n": len(ids),
            "rule": "mean + 0.01*std*N(0,1) over the checkpoint's own rows below the map rows, with the noise these ids "
                    "have in the extension's draw (seed 0; eo/finetune/extend.compact_map_rows)",
            "before": {"norm_median": float(before.float().norm(dim=1).median()),
                       "cosine_to_reset_median": float(cos.median())},
            "after": {"norm_median": float(after.float().norm(dim=1).median()),
                      "rows_sha256": hashlib.sha256(after.float().numpy().tobytes()).hexdigest()}}


def write_continued(checkpoint: Path, base: Path, out: Path, admission: Optional[Path] = None,
                    note: str = "", reset_map: Optional[str] = None) -> Dict:
    """Package a training checkpoint of a `continue` run as a fine-tune base: its weights and config.json copied
    into `out` beside a `continued.json`, then verified back. Refuses unless the base passes verify_extension here
    (weights hashed) at the checkpoint's vocabulary, the run's pretrain_init.json names that base's weights, the
    checkpoint is its trainer state's step, and `out` does not exist. `admission`: a json recording why this
    checkpoint is the base (kept by path and SHA-256, with its top-level scalars). `reset_map`: write map rows the run
    never trained as the extension wrote them ("all", or one held-out map task; module docstring, RESETTING ROWS)."""
    import datetime
    import socket
    checkpoint, base, out = Path(checkpoint).resolve(), Path(base).resolve(), Path(out)
    run_dir = checkpoint.parent
    if out.exists():
        raise FileExistsError(f"{out} exists: a packaged base is never rewritten")
    pi = json.loads((run_dir / "pretrain_init.json").read_text())
    cfg = json.loads((checkpoint / "config.json").read_text())
    vocab = int(cfg["vocab_size"])
    ext = verify_extension(base, vocab, check_hash=True)
    if ext.get("kind") == "continued":
        raise RuntimeError(f"{base} is itself a continued base: package from the extension it continued from")
    ts = json.loads((checkpoint / "trainer_state.json").read_text())
    step = int(ts["global_step"])
    if checkpoint.name != f"checkpoint-{step}":
        raise RuntimeError(f"{checkpoint}: its trainer state is at step {step}")
    wf = _weights(checkpoint)
    rows = lay = None
    if reset_map is not None:
        from eo.data import map_vocab as MV
        if vocab != MV.LAYOUT_C.total:
            raise RuntimeError(f"reset_map is the compact map table's ({MV.LAYOUT_C.total} ids), not {vocab}'s")
        lay = MV.LAYOUT_C
        rows = map_rows_to_reset(reset_map, json.loads((run_dir / "temporal_data.json").read_text()), lay)
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        raise FileExistsError(f"{tmp} exists: a previous attempt stopped there; look at it and remove it")
    tmp.mkdir(parents=True)
    shutil.copy2(checkpoint / "config.json", tmp / "config.json")
    src_sha = _sha256(wf)
    row_reset = None
    if rows is None:
        shutil.copy2(wf, tmp / wf.name)
        sha = _sha256(tmp / wf.name)
        if sha != src_sha:
            raise RuntimeError(f"the copy of {wf} does not hash to its source")
    else:
        row_reset = {"reset_map": reset_map, "source_weights_sha256": src_sha,
                     **_reset_map_rows(wf, tmp / wf.name, rows, lay)}
        sha = _sha256(tmp / wf.name)
    doc = {"kind": "continued", "version": 1,
           "what": "a training checkpoint of a run that continued from a verified extended base, packaged as a "
                   "fine-tune base (eo/finetune/init.py write_continued)",
           "run": run_dir.name, "step": step, "max_steps": ts.get("max_steps"),
           "source_checkpoint": str(checkpoint), "vocab_size": vocab,
           "weights_file": wf.name, "weights_sha256": sha,
           "config_sha256": _sha256(tmp / "config.json"),
           "trainer_state_sha256": _sha256(checkpoint / "trainer_state.json"),
           "base": {"path": str(base), "weights_sha256": ext["weights_sha256"], "extension": ext},
           "pretrain_init": pi, "note": note,
           "packaged": {"at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                        "host": socket.gethostname()}}
    if row_reset is not None:
        doc["row_reset"] = row_reset
    if admission is not None:
        adm = json.loads(Path(admission).read_text())
        doc["admission"] = {"record": str(Path(admission).resolve()), "sha256": _sha256(Path(admission)),
                            **{k: v for k, v in adm.items() if isinstance(v, (int, float, str, bool))}}
    dj = run_dir / "temporal_data.json"
    if dj.is_file():
        # the run's data record (pretrain.py writes it for a dataset with data_settings), kept since 2026-12-06: what
        # the run trained on, which check_reset_skip reads (Paper C Thread 1's M arms). Optional: older records lack it.
        doc["data"] = json.loads(dj.read_text())
        doc["data_sha256"] = _sha256(dj)
    (tmp / CONTINUED).write_text(json.dumps(doc, indent=2) + "\n")
    verify_continued(tmp, vocab, check_hash=True)
    tmp.rename(out)
    return verify_extension(out, vocab, check_hash=True)


def strict_load(model, ckpt_dir: Path) -> Dict:
    state = _load_state(_weights(ckpt_dir))
    missing, unexpected = model.load_state_dict(state, strict=False)
    tied = getattr(model.config, "tie_word_embeddings", False)
    allowed = {"lm_head.weight"} if tied else set()
    bad_missing = sorted(set(missing) - allowed)
    if unexpected or bad_missing:
        raise RuntimeError(f"partial load from {ckpt_dir}: missing {bad_missing[:5]} "
                           f"({len(bad_missing)}), unexpected {list(unexpected)[:5]} "
                           f"({len(unexpected)}). Refusing: this is exactly the silent "
                           f"partial load the resume checks exist for.")
    return {"tensors": len(state), "missing_allowed": sorted(set(missing) & allowed)}


def _ben_registry(cfg):
    """BEN's id layout for this run: ben_vocab (v1), or ben_vocab_nc under multimodal.vocab nc (A4 Step 4)."""
    from lm_dataset.modality_registry import get_registry
    return get_registry(cfg)


def frozen_rows(cfg) -> int:
    """How many leading vocabulary rows LoRA and head freeze: the pretraining vocabulary. BEN: its registry's BASE
    (ben_vocab 87,556; ben_vocab_nc 81,188). A2's segmentation (dataset geobench_seg): the temporal base the map
    rows were appended to, derived from the model's size (eo/data/map_vocab.py), so the map rows, and only they,
    train."""
    if cfg.get("dataset") == "geobench_seg":
        from eo.data import map_vocab as MV
        return MV.for_total(int(cfg.model_config.vocab_size)).base_vocab
    return int(_ben_registry(cfg).BASE)


def trainable_rows(cfg) -> Optional[int]:
    """How many rows after frozen_rows train under LoRA and head; None = every row after them. BEN on nc: its 21
    (ben_vocab_nc.TRAIN_ROWS), every row after them frozen as the split's tail (eo/finetune/lora.py): the 87 date rows,
    and in the compact map table (85,680) the map rows too. So the trainable rows are BEN's by id, whatever follows."""
    if cfg.get("dataset") == "geobench_seg":
        return None
    rows = getattr(_ben_registry(cfg), "TRAIN_ROWS", None)
    if rows is None:
        return None
    if int(rows[0]) != frozen_rows(cfg):
        raise RuntimeError(f"the registry's trainable rows {rows} do not start at its frozen rows {frozen_rows(cfg)}")
    return int(rows[1]) - int(rows[0])


RESET_KEY = "reset"       # finetune.reset (default true); false skips BEN's reset (check_reset_skip, 2026-12-06)


def _reset_key(cfg) -> bool:
    v = (cfg.get("finetune") or {}).get(RESET_KEY, True)
    if not isinstance(v, bool):
        raise ValueError(f"finetune.{RESET_KEY} must be true or false, got {v!r}")
    return v


def reset_spec(cfg) -> Optional[Dict]:
    """The rows a fine-tune resets before it starts (extend.reset_rows), or None: BEN on nc resets its 21 rows,
    which the temporal base reserves and never trains (ben_vocab_nc.RESET). `finetune.reset: false` resets nothing;
    check_reset_skip says where that is allowed."""
    if cfg.get("dataset") == "geobench_seg":
        return None
    spec = getattr(_ben_registry(cfg), "RESET", None)
    return None if spec is None or not _reset_key(cfg) else dict(spec)


def check_reset_skip(cfg, base_doc: Dict) -> Optional[Dict]:
    """None unless `finetune.reset` is false; then the skip's record, or a refusal with the reason.

    Skipping BEN's reset keeps BEN's rows as the base has them, so it is allowed only where a run trained them: BEN on
    nc (a registry with RESET), from a continued base (write_continued) whose run reset BEN's rows at its start
    (pretrain_init reset "ben") and then trained BEN (its data record: dataset thread1_mix, tasks trained, BEN among
    them and not served as replay). That is Paper C Thread 1's M1+L on M1 or M1-K. M0 (replay only), N6's packaged base
    and every extension base are refused: their BEN rows were never trained."""
    if _reset_key(cfg):
        return None
    if cfg.get("dataset") == "geobench_seg" or getattr(_ben_registry(cfg), "RESET", None) is None:
        raise ValueError(f"finetune.{RESET_KEY} false skips BEN's reset on nc; this run resets nothing anyway")
    if base_doc.get("kind") != "continued":
        raise RuntimeError(f"finetune.{RESET_KEY} false: the base is an extension (or its record has no kind), whose "
                           f"BEN rows no run has trained")
    pi = base_doc.get("pretrain_init") or {}
    if pi.get("reset") != "ben":
        raise RuntimeError(f"finetune.{RESET_KEY} false: the base's run did not reset BEN's rows at its start "
                           f"(pretrain_init reset {pi.get('reset')!r}), so they are not rows it trained")
    data = base_doc.get("data") or {}
    t1 = data.get("thread1") or {}
    trained = (data.get("dataset") == "thread1_mix" and t1.get("train_tasks") is True
               and "ben" in (t1.get("tasks") or {}) and "ben" not in (t1.get("as_replay") or []))
    if not trained:
        raise RuntimeError(f"finetune.{RESET_KEY} false: the base's data record does not train BEN (dataset "
                           f"{data.get('dataset')!r}, train_tasks {t1.get('train_tasks')!r}, as_replay "
                           f"{t1.get('as_replay')!r}, tasks {sorted(t1.get('tasks') or {})})")
    return {"skipped": True, "why": f"finetune.{RESET_KEY} false: the base's run trained BEN's rows",
            "base_run": base_doc.get("run"), "base_step": base_doc.get("step"),
            "base_data_sha256": base_doc.get("data_sha256")}


def expected_vocab(cfg) -> int:
    if cfg.get("dataset") == "geobench_seg":
        # the map registry the model's size names (lm_dataset/modality_registry): A2's full layout, 161,665, or Paper C's
        # compact map_c at 85,680 (eo/data/map_vocab_c.py); any other size reads the full one's and is refused
        from lm_dataset.modality_registry import get_registry
        return int(get_registry(cfg).TOTAL_VOCAB_SIZE)
    # BEN: its registry's table, or a size the registry accepts beside it (BEN on nc in the compact map table, 85,680:
    # modality_registry.accepted_vocab_sizes), when the config builds the model at that size
    from lm_dataset.modality_registry import accepted_vocab_sizes
    n = (cfg.get("model_config") or {}).get("vocab_size")
    if n is not None and str(n) != "???" and int(n) in accepted_vocab_sizes(cfg):
        return int(n)
    return int(_ben_registry(cfg).TOTAL_VOCAB_SIZE)


def continue_lora(model, cfg, base_doc: Dict) -> Dict:
    """Load a kept save of an earlier LoRA fine-tune of the same base over the freshly wrapped model (module
    docstring, CONTINUING). Call after `apply_lora`. Raises with the reason if any check fails."""
    ft = cfg.finetune
    ck = Path(str(ft.continue_from))
    if ft.regime != "lora":
        raise ValueError(f"finetune.continue_from continues a LoRA fine-tune; regime is {ft.regime!r}")
    if not ck.is_dir():
        raise FileNotFoundError(f"finetune.continue_from {ck} is not a directory")
    fij = ck.parent / "finetune_init.json"
    if not fij.is_file():
        raise RuntimeError(f"{fij} missing: {ck} is not a save of a fine-tune run")
    prev = json.loads(fij.read_text())
    if prev.get("regime") != "lora":
        raise RuntimeError(f"{fij}: regime {prev.get('regime')!r}, not lora")
    if prev.get("weights_sha256") != base_doc["weights_sha256"]:
        raise RuntimeError(f"{fij}: that run started from base {str(prev.get('weights_sha256'))[:12]}, this one from "
                           f"{base_doc['weights_sha256'][:12]}: another base")
    pl = prev.get("lora") or {}
    if int(pl.get("rank", -1)) != int(ft.lora.r) or float(pl.get("alpha", -1)) != float(ft.lora.alpha):
        raise RuntimeError(f"{fij}: LoRA rank {pl.get('rank')} alpha {pl.get('alpha')}, this run "
                           f"{ft.lora.r} / {ft.lora.alpha}")
    wf = _weights(ck)
    state = _load_state(wf)
    own = model.state_dict()
    missing, unexpected = sorted(set(own) - set(state)), sorted(set(state) - set(own))
    if missing or unexpected:
        raise RuntimeError(f"{ck}: keys differ from the wrapped model's: missing {missing[:4]} ({len(missing)}), "
                           f"unexpected {unexpected[:4]} ({len(unexpected)})")
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    moved = [n for n in frozen if state[n].shape != own[n].shape or not torch.equal(state[n].to(own[n].dtype), own[n])]
    if moved:
        raise RuntimeError(f"{ck}: {len(moved)} frozen tensors differ from the base's ({moved[:3]}): not a LoRA save "
                           f"of this base, or its frozen weights moved")
    change = max(float((state[n].to(own[n].dtype) - own[n]).abs().max()) for n in trainable)
    model.load_state_dict(state, strict=True)
    ts = ck / "trainer_state.json"
    return {"continue_from": str(ck), "run": ck.parent.name,
            "step": int(json.loads(ts.read_text())["global_step"]) if ts.is_file() else None,
            "weights_file": wf.name, "weights_sha256": _sha256(wf), "frozen_tensors_equal_base": len(frozen),
            "trainable_tensors_loaded": len(trainable), "max_abs_change_from_fresh": change, "previous_init": prev}


def init_from(model, cfg) -> Dict:
    """pretrain.py's hook: strict-load the extended checkpoint, then apply the regime."""
    ft = cfg.finetune
    vocab = int(model.config.vocab_size)
    if vocab != expected_vocab(cfg):
        raise RuntimeError(f"model built at vocab {vocab}, the {cfg.get('dataset')} registry is {expected_vocab(cfg)}")
    n_old = frozen_rows(cfg)
    if ft.regime == "scratch":
        # L4's reference: the same architecture, randomly initialized, nothing loaded.
        if ft.get("init_from"):
            raise ValueError("finetune.regime=scratch takes no init_from")
        X.assert_tied(model)
        for p in model.parameters():
            p.requires_grad_(True)
        n = int(sum(p.numel() for p in model.parameters()))
        return {"init_from": None, "regime": "scratch", "trainable_params": n, "total_params": n}
    init_dir = Path(str(ft.init_from))
    ext = verify_extension(init_dir, vocab)
    load = strict_load(model, init_dir)
    X.assert_tied(model)
    report = {"init_from": str(init_dir), "extension_source": ext["source_checkpoint"],
              "weights_sha256": ext["weights_sha256"], "load": load,
              "regime": str(ft.regime), "init_kind": ext.get("kind", "extension")}
    skip = check_reset_skip(cfg, ext)              # finetune.reset false: allowed, recorded, or refused
    if skip is not None:
        report["reset"] = skip
    spec = reset_spec(cfg)
    if spec is not None:
        # BEN on an nc temporal base (A4 Step 4): its reserved rows, reset as the extension wrote them, before
        # the regime splits the table. Recorded, with the rows' hash, in finetune_init.json.
        report["reset"] = X.reset_rows(model, **spec)
    n_new = trainable_rows(cfg)
    if ft.regime == "lora":
        if cfg.recursive.get("enable"):
            raise NotImplementedError(
                "LoRA on a recursive/MoR model: the shared block's adapter must be shared "
                "across recursion steps and verified as the same tensor (PHASE6_PLAN §4.6). "
                "Only the vanilla arm (B10) is wired so far.")
        report["lora"] = LR.apply_lora(model, int(ft.lora.r), float(ft.lora.alpha), n_old, n_new)
        if ft.get("continue_from"):
            report["continued"] = continue_lora(model, cfg, ext)
    elif ft.get("continue_from"):
        raise ValueError(f"finetune.continue_from continues a LoRA fine-tune; regime is {ft.regime!r}")
    elif ft.regime == "head":
        report["head"] = LR.apply_head(model, n_old, n_new)
    elif ft.regime == "full":
        for p in model.parameters():
            p.requires_grad_(True)
    else:
        raise ValueError(f"finetune.regime must be 'full', 'lora', 'head' or 'scratch', got {ft.regime!r}")
    report["trainable_params"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    report["total_params"] = int(sum(p.numel() for p in model.parameters()))
    return report


def build_finetuned(config_name: str, checkpoint: Optional[str], device: str = "cuda",
                    overrides: Optional[Sequence[str]] = None):
    """A fine-tuned (or extended-base, `checkpoint=None` -> finetune.init_from) model, for eval.

    Built exactly as training built it: compose the BEN config, build at its registry's size, apply the
    regime's structure (LoRA wraps BEFORE loading, so the keys match), then strict-load. The base itself
    (`checkpoint=None`) gets the fine-tune's reset of its reserved rows, so it is read as a fine-tune starts.
    """
    from eo.generate.conditional import build_model
    model, cfg = build_model(config_name, None, device="cpu", overrides=overrides)
    ft = cfg.finetune
    if checkpoint is None:
        doc = verify_extension(Path(str(ft.init_from)), int(model.config.vocab_size))
        strict_load(model, Path(str(ft.init_from)))
        X.assert_tied(model)
        check_reset_skip(cfg, doc)
        spec = reset_spec(cfg)
        if spec is not None:
            X.reset_rows(model, **spec)
    else:
        n_old, n_new = frozen_rows(cfg), trainable_rows(cfg)
        if ft.regime == "lora":
            LR.apply_lora(model, int(ft.lora.r), float(ft.lora.alpha), n_old, n_new)
        elif ft.regime == "head":
            LR.apply_head(model, n_old, n_new)
        strict_load(model, Path(checkpoint))
        if ft.regime not in ("lora", "head"):
            X.assert_tied(model)
    model.to(device).eval()
    return model, cfg
