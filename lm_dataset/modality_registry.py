"""Resolve which vocabulary registry a run uses, from its config.

WHY THIS EXISTS. There are two vocabulary registries in this repo and they are
NOT interchangeable:

    lm_dataset/multimodal_vocab_shared_caption_scene_desc.py   CLEVR / COCO
    eo/data/eo_vocab.py                                    TerraMesh (EO)

They expose the same names (`MODALITY_TO_ID`, `ID_TO_MODALITY`, `get_modality`,
`TOTAL_VOCAB_SIZE`, `PAD_ID`) over completely different id spaces. Before this
module existed, `util/trainer_pt.py` imported `ID_TO_MODALITY` from the CLEVR
registry at *module scope*, so an EO run resolved its modality ids against
CLEVR's names. That does not crash — it silently mislabels, and partly drops:

    EO id 1 (S2L2A)  -> logged as 'tok_rgb@256'
    EO id 2 (S1GRD)  -> logged as 'tok_depth@256'
    EO id 3 (S1RTC)  -> logged as 'tok_normal@256'
    EO id 4 (DEM)    -> logged as 'caption'
    EO id 5 (NDVI)   -> logged as 'scene_desc'
    EO id 6 (LULC)   -> absent from CLEVR's dict: NEVER LOGGED AT ALL
    EO id 7 (Coords) -> absent from CLEVR's dict: NEVER LOGGED AT ALL

Per-modality losses feed Phase 5's routing analysis directly, so this is a
correctness bug in the measurement, not a cosmetic one. See docs worklog §4
item 15 and PHASE2_PLAN.md step 5.2.

The registry is a property of the DATASET (what the tokens were written
against), not of the model, so it is selected from `cfg.dataset`.

Imports are lazy and per-branch on purpose: a CLEVR run must not import the EO
registry and vice versa. `verify_step7.py` V0 holds CLEVR's dataset output
bit-identical, and the cheapest way to keep that true is to not touch the CLEVR
import path at all.
"""
from __future__ import annotations

from types import ModuleType
from typing import Dict, List, Optional

# Which registry each multimodal dataset's tokens were written against.
# clevr/coco both go through MultimodalTokenizedDataset, which imports the
# CLEVR registry directly (multimodal_tokenized_dataset.py:22).
_REGISTRY_BY_DATASET: Dict[str, str] = {
    "clevr_multimodal": "clevr",
    "coco_multimodal": "clevr",
    "terramesh_multimodal": "eo",
    # Phase 6: BigEarthNet S1/S2 -> label block. Its ids are eo_vocab's plus 21
    # appended after PAD (eo/data/ben_vocab.py), so it is a registry of its own.
    "ben_multimodal": "eo_ben",
    # The temporal stage: BEN's ids kept, then the date rows appended after them
    # (eo/data/temporal_vocab.py).
    "terramesh_temporal": "eo_temporal",
    # A2 (segmentation as generated RGB map tokens): GEO-Bench-2 inputs, then a map block whose ids are
    # appended after the nc temporal base's (eo/data/map_vocab.py).
    "geobench_seg": "eo_map",
    # A2's R1 (2026-11-22): TerraMesh train scenes with each ssl4eos12 row's LULC as a map block, in the same map
    # layout over A2's base (eo/data/map_mix_dataset.py).
    "terramesh_map": "eo_map",
    # Paper C Thread 1's M arms (eo/data/thread1_mix.py): replay, BEN and the maps in one table, the compact map layout
    # (85,680, eo/data/map_vocab_c.py), whose base keeps the temporal and BEN ids unchanged.
    "thread1_mix": "eo_map",
}

CLEVR_REGISTRY = "lm_dataset.multimodal_vocab_shared_caption_scene_desc"
EO_REGISTRY = "eo.data.eo_vocab"
BEN_REGISTRY = "eo.data.ben_vocab"
TEMPORAL_REGISTRY = "eo.data.temporal_vocab"
MAP_REGISTRY = "eo.data.map_vocab"
_MODULE_BY_KIND = {"clevr": CLEVR_REGISTRY, "eo": EO_REGISTRY, "eo_ben": BEN_REGISTRY,
                   "eo_temporal": TEMPORAL_REGISTRY, "eo_map": MAP_REGISTRY}


def dataset_names(cfg) -> List[str]:
    """The configured dataset names, comma-separated list allowed."""
    raw = cfg.get("dataset") if hasattr(cfg, "get") else getattr(cfg, "dataset", None)
    if raw is None:
        return []
    return [d.strip() for d in str(raw).split(",") if d.strip()]


def registry_kind(cfg) -> Optional[str]:
    """'clevr', 'eo', or None when this is not a multimodal run.

    Raises if a run somehow mixes datasets belonging to different registries --
    there is no single id space in that case, so every downstream consumer would
    be wrong in a way it could not detect.
    """
    kinds = {_REGISTRY_BY_DATASET[d] for d in dataset_names(cfg)
             if d in _REGISTRY_BY_DATASET}
    if not kinds:
        return None
    if len(kinds) > 1:
        raise ValueError(
            f"Datasets {dataset_names(cfg)} span more than one vocabulary registry "
            f"({sorted(kinds)}). Their token ids mean different things and cannot "
            f"share one embedding table."
        )
    return kinds.pop()


def is_eo(cfg) -> bool:
    """An EO-family run: TerraMesh pretraining, its temporal stage, a BigEarthNet or a segmentation fine-tune."""
    return registry_kind(cfg) in ("eo", "eo_ben", "eo_temporal", "eo_map")


def vocab_layout(cfg) -> str:
    """`multimodal.vocab`: "v1" (eo_vocab, the default) or "nc" (eo_vocab_nc, no Coords; 2026-11-14).

    The Coords-free layout is a second id space over the same image codebooks (eo/data/eo_vocab_nc.py),
    so it is chosen per run here, beside the dataset's registry: for TerraMesh pretraining, and for the
    temporal stage since 2026-11-17 (eo/data/temporal_vocab_nc.py, the date rows appended to nc as
    temporal_vocab appends them to v1). A2's map registry (dataset geobench_seg) is built on the nc temporal
    base only. BEN on nc (A4 Step 4, 2026-11-30): eo/data/ben_vocab_nc.py, BEN's 21 ids where
    temporal_vocab_nc reserves them, in the nc temporal table (81,296 ids).
    """
    mm = cfg.get("multimodal") if hasattr(cfg, "get") else None
    name = (mm.get("vocab") if mm is not None and hasattr(mm, "get") else None) or "v1"
    if name not in ("v1", "nc"):
        raise ValueError(f"multimodal.vocab {name!r}: v1 (eo_vocab) or nc (eo_vocab_nc, no Coords)")
    if name == "nc" and registry_kind(cfg) not in ("eo", "eo_temporal", "eo_map", "eo_ben"):
        raise ValueError(f"multimodal.vocab nc exists for TerraMesh pretraining, its temporal stage, A2's maps and "
                         f"BEN only, not for dataset(s) {dataset_names(cfg)}")
    return name


def get_registry(cfg) -> ModuleType:
    """The vocabulary registry module this run's tokens were written against."""
    import importlib

    kind = registry_kind(cfg)
    if kind is None:
        raise ValueError(
            f"No multimodal vocabulary registry applies to dataset(s) "
            f"{dataset_names(cfg)}. Known: {sorted(_REGISTRY_BY_DATASET)}."
        )
    if kind == "eo" and vocab_layout(cfg) == "nc":
        return importlib.import_module("eo.data.eo_vocab_nc")
    if kind == "eo_temporal" and vocab_layout(cfg) == "nc":
        return importlib.import_module("eo.data.temporal_vocab_nc")
    if kind == "eo_ben" and vocab_layout(cfg) == "nc":
        return importlib.import_module("eo.data.ben_vocab_nc")
    if kind == "eo_map":
        # Two map layouts over one base, told apart by the model's SIZE (eo/data/map_vocab.py, THE COMPACT LAYOUT):
        # 85,680 ids is Paper C's compact layout, map_c; any other size keeps A2's full layout, as before.
        mc = cfg.get("model_config") if hasattr(cfg, "get") else None
        size = mc.get("vocab_size") if mc is not None and hasattr(mc, "get") else None
        compact = importlib.import_module("eo.data.map_vocab").TOTAL_VOCAB_SIZE_C
        if size is not None and str(size) != "???" and int(size) == compact:
            return importlib.import_module("eo.data.map_vocab_c")
    return importlib.import_module(_MODULE_BY_KIND[kind])


def get_id_to_modality(cfg) -> Dict[int, str]:
    """{modality_id: name} for per-modality loss logging.

    Empty dict for a non-multimodal run, so callers can treat "no per-modality
    breakdown" uniformly rather than special-casing.
    """
    if registry_kind(cfg) is None:
        return {}
    return dict(get_registry(cfg).ID_TO_MODALITY)


def accepted_vocab_sizes(cfg) -> tuple:
    """The model sizes a run's registry accepts: its TOTAL_VOCAB_SIZE, and for BEN on nc (ben_vocab_nc) also Paper C's
    compact map table (85,680, eo/data/map_vocab.py map_c). That table's first 81,296 rows are the nc temporal table
    BEN's ids live in, unchanged, and BEN never reads the map rows after them: Thread 1's M arms train BEN there, and
    BEN's reads and fine-tunes of them (M1+L) run at that size. No other registry gains a size."""
    import importlib

    R = get_registry(cfg)
    sizes = (int(R.TOTAL_VOCAB_SIZE),)
    if registry_kind(cfg) == "eo_ben" and getattr(R, "NAME", None) == "nc":
        sizes += (int(importlib.import_module("eo.data.map_vocab").TOTAL_VOCAB_SIZE_C),)
    return sizes


def assert_vocab_size(cfg) -> Optional[int]:
    """Fail at startup if `model_config.vocab_size` disagrees with the registry.

    Nothing in the repo derived or checked this: `vocab_size` is a hand-written
    literal in the YAML. Getting it wrong does not reliably crash --

      * too SMALL -> real token ids index past the embedding table. That one at
        least raises, though far from the cause.
      * too LARGE -> the extra rows are simply never reached. Training runs,
        converges, and silently carries dead parameters; the loss baseline
        ln(V) no longer matches the vocabulary actually in use.

    Returns the expected size (or the configured one when the registry accepts
    it beside its own: accepted_vocab_sizes), or None when the check does not apply (not a
    multimodal run, or no explicit model_config.vocab_size -- e.g. the
    use_pretrained_weights path, which takes vocab_size from the checkpoint).
    """
    if registry_kind(cfg) is None:
        return None
    model_config = cfg.get("model_config") if hasattr(cfg, "get") else None
    if not model_config or "vocab_size" not in model_config:
        return None

    expected = int(get_registry(cfg).TOTAL_VOCAB_SIZE)
    configured = int(model_config["vocab_size"])
    if configured != expected and configured in accepted_vocab_sizes(cfg):
        return configured                          # BEN in the compact map table (accepted_vocab_sizes)
    if configured != expected:
        raise ValueError(
            f"model_config.vocab_size={configured} disagrees with the "
            f"{registry_kind(cfg)} registry's TOTAL_VOCAB_SIZE={expected} "
            f"(dataset: {', '.join(dataset_names(cfg))}).\n"
            f"  Fix the config rather than the registry: the registry is derived "
            f"from the tokenizer codebooks and is the single source of truth.\n"
            f"  too small -> token ids index past the embedding table; "
            f"too large -> silently dead embedding rows and a wrong ln(V) baseline."
        )
    return expected
