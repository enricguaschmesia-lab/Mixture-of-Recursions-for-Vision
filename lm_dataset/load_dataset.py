import os
from pathlib import Path

from lm_dataset.multimodal_tokenized_dataset import MultimodalTokenizedDataset
from paths import PROJECT_ROOT

num_proc = 24


# Root of the pre-tokenized CLEVR dataset (expects <root>/<split>/<modality>/<stem>.{npy,json}).
# Override per-machine via: export CLEVR_ROOT=/path/to/clevr_dataset
CLEVR_ROOT = os.environ.get("CLEVR_ROOT", os.path.join(PROJECT_ROOT, "data", "clevr_dataset"))

COCO_ROOT = os.environ.get("COCO_ROOT", os.path.join(PROJECT_ROOT, "data", "coco_dataset"))

# Root of the Phase-1 tokenized TerraMesh split (contains <MOD>_tok/ and
# tok_index.parquet). Override with: export TERRAMESH_TOK_ROOT=/path/to/val
TERRAMESH_TOK_ROOT = os.environ.get(
    "TERRAMESH_TOK_ROOT", "/data/enric/data/TerraMesh/val"
)

# Root of the tokenized BigEarthNet v1 (index_v1.parquet + <MOD>_tok224/). Phase 6.
BEN_ROOT = os.environ.get("BEN_ROOT", "/data/enric/data/BigEarthNet")

MULTIMODAL_DATASETS = {
    "clevr_multimodal": {
        "root_dir": CLEVR_ROOT,
    },
    "coco_multimodal": {
        "root_dir": COCO_ROOT,
    },
    "terramesh_multimodal": {
        "root_dir": TERRAMESH_TOK_ROOT,
    },
    # Phase 6: BigEarthNet S1/S2 tokens -> label block (eo/data/ben_dataset.py).
    "ben_multimodal": {
        "root_dir": BEN_ROOT,
    },
    # The temporal stage (A1 Step 4): whole locations and Major TOM scenes, one micro-batch per
    # index (eo/data/temporal_dataset.py). Val's root; a train run reads TERRAMESH_TRAIN_TOK_ROOT.
    "terramesh_temporal": {
        "root_dir": TERRAMESH_TOK_ROOT,
    },
    # A2: GEO-Bench-2 inputs -> an RGB map block (eo/data/seg_dataset.py). Its root is `seg.root`.
    "geobench_seg": {
        "root_dir": None,
    },
    # A2's R1 mid-training: train scenes with their LULC as RGB map tokens, mixed with Major TOM scenes at half the
    # tokens (eo/data/map_mix_dataset.py). Its roots are TERRAMESH_TRAIN_TOK_ROOT and val_clean; its maps r1.*_maps.
    "terramesh_map": {
        "root_dir": TERRAMESH_TOK_ROOT,
    },
    # Paper C Thread 1's M arms: N6's temporal stream as replay, and four tasks' specialist examples, one stream per
    # micro-batch (eo/data/thread1_mix.py). Its roots are the temporal stage's and the specialists' own.
    "thread1_mix": {
        "root_dir": None,
    },
}



def _build_terramesh(cfg, mm_cfg, root_dir, want="train", max_length=None):
    """Construct the EO dataset, applying the held-out split if one is configured.

    `max_length` overrides cfg.max_length: the temporal stage's single-date eval set keeps T360's
    1,048 while its sequences run to 2,793 (A1 finding 11).

    `multimodal.eval_split` names the committed split artifact (a path, or a
    bare tag resolved to eo/data/eval_rows_<tag>.json). When it is null the
    dataset is the full 89,088 rows and there is no eval set -- the Phase 2
    behaviour, kept so the smoke path and the CLEVR-comparison runs are
    unchanged.

    ⚠ Train is the COMPLEMENT of eval, computed here rather than stored, so the
    two cannot overlap by construction. A second committed row list would be
    one more thing that can drift.

    `multimodal.token_set` (original | clean, default original) picks the token
    root here, for training and in-training evaluation alike, so the run's
    config records which tokens it saw (eo/terramesh_tok/clean.py).
    """
    from eo.data.terramesh_token_dataset import TerraMeshTokenDataset
    from eo.data.eval_split import default_split_path, load_eval_rows, train_rows_from_eval
    from eo.terramesh_tok.clean import resolve_token_root

    token_set = mm_cfg.get("token_set", "original")
    max_length = cfg.max_length if max_length is None else int(max_length)
    if want == "train" and mm_cfg.get("split", "val") == "train":
        # The TRAIN split (2026-10-25): every row of its own consolidated root, from
        # TERRAMESH_TRAIN_TOK_ROOT. Evaluation stays on val's held-out rows (want="eval"
        # takes the path below), so train and eval never share a root or a row.
        from eo.terramesh_tok.train_split import resolve_train_root
        root_dir = str(resolve_train_root(os.environ.get("TERRAMESH_TRAIN_TOK_ROOT"), token_set,
                                          allow_partial=bool(mm_cfg.get("allow_partial_train_root", False))))
        print(f"TerraMesh train split: {root_dir} (train, every row)")
        return TerraMeshTokenDataset(
            root_dir=root_dir,
            split="train",
            active_modalities=mm_cfg.get("active_modalities", None),
            max_length=max_length,
            modality_order=mm_cfg.get("modality_order", "fixed"),
            seed=cfg.get("seed", 42),
            shuffle_image_patches=mm_cfg.get("shuffle_image_patches", False),
            rows=None,
            vocab=mm_cfg.get("vocab", None) or "v1",
        )
    root_dir = str(resolve_token_root(root_dir, token_set))
    print(f"TerraMesh token set: {token_set} -> {root_dir} ({want})")

    split_ref = mm_cfg.get("eval_split", None)
    rows = None
    if split_ref is not None:
        path = Path(split_ref)
        if not path.suffix:                      # a bare tag, e.g. "v1"
            path = default_split_path(str(split_ref))
        elif not path.is_absolute():
            path = Path(PROJECT_ROOT) / path
        eval_rows = load_eval_rows(path=path, root_dir=root_dir)
        if want == "eval":
            rows = eval_rows
        else:
            import numpy as np

            n_total = len(np.load(Path(root_dir) / "Coords_tok" / "present.npy", mmap_mode="r"))
            rows = train_rows_from_eval(eval_rows, n_total)
    elif want == "eval":
        return None

    return TerraMeshTokenDataset(
        root_dir=root_dir,
        split="val",                   # this path always reads val's root (a train run's eval too)
        active_modalities=mm_cfg.get("active_modalities", None),
        max_length=max_length,
        modality_order=mm_cfg.get("modality_order", "fixed"),
        seed=cfg.get("seed", 42),
        shuffle_image_patches=mm_cfg.get("shuffle_image_patches", False),
        rows=rows,
        vocab=mm_cfg.get("vocab", None) or "v1",
    )


def _build_ben(cfg, want="train"):
    """BigEarthNet fine-tuning data. `ben.train_role` / `ben.eval_role` name index columns.

    Train draws its input set per example and epoch; eval uses the same RANDOM policy with a
    fixed epoch (0), so the teacher-forced eval loss is a fixed mix of the three conditions.
    The per-condition test is not run here (eo/scripts/eval_ben.py).

    PHASE6_PLAN §2c (2026-10-18), both absent from every earlier overlay:
      ben.conditions / ben.gen_s2   L10: the random draw's conditions, and the generated-S2 token dir
      ben.unlab                     L11b: {role, teacher, condition, ratio}; training only, the
                                    teacher-block examples on top of the labelled ones (BenMixDataset)
    """
    if ((cfg.get("ben") or {}).get("output", None) or "set") != "set":
        # A4's other output designs (docs/plans/a4_ben_v2_design.md): eo/data/ben_design.py. Absent or "set": below, as before.
        from eo.data.ben_design import build as build_design
        return build_design(cfg, want)
    from eo.data.ben_dataset import BenMixDataset, BenTokenDataset, from_config

    bcfg = cfg.get("ben", {})
    role = bcfg.get("train_role", "ft_train") if want == "train" else bcfg.get("eval_role", None)
    if role is None:
        return None
    root = MULTIMODAL_DATASETS["ben_multimodal"]["root_dir"]
    # ben.source (v1, the default, or benv2), ben.root and the run's id layout (A4 Step 4): from_config. BEN v1's
    # root stays this table's BEN_ROOT, as before.
    v1 = (bcfg.get("source", None) or "v1") == "v1"
    ds = from_config(cfg, role, max_length=cfg.max_length, **({"root": root} if v1 else {}))
    print(f"BEN {want}: source {ds.source}, layout {ds.V.__name__}, role {role}, {len(ds)} patches, loss on "
          f"{ds.loss_on}, conditions {ds.conditions}, max_length {ds.max_length} (required {ds.required_length})"
          + (f", order {ds.order}, oversample {ds.oversample}, dihedral {ds.dihedral}"     # the A4 optimisation's options
             if getattr(ds, "order", "canonical") != "canonical" or getattr(ds, "oversample", None)
             or getattr(ds, "dihedral", None) else ""))
    unl = bcfg.get("unlab", None)
    if want == "train" and unl:
        u = BenTokenDataset(root=root, role=unl["role"], condition=unl.get("condition", "S1"),
                            seed=cfg.get("seed", 42), max_length=cfg.max_length,
                            loss_on=bcfg.get("loss_on", "labels"), teacher=unl["teacher"])
        ds = BenMixDataset(ds, u, ratio=float(unl.get("ratio", 1.0)), seed=cfg.get("seed", 42))
        print(f"BEN train + unlabelled: {unl['role']} ({len(u)} patches, condition {u.condition}, teacher "
              f"{unl['teacher']}, K {u._tmasks.shape[1]}): {ds.n_unlab} per epoch on top of {ds.n_lab} labelled")
    return ds


def _build_temporal(cfg, want="train"):
    """The temporal stage (A1 Step 4, eo/data/temporal_dataset.py). Train: one micro-batch per index.
    Eval: {"single": the held-out rows built exactly as T360's eval set, at the stage's single-date
    length (finding 11), "temporal": the dev locations}, which HF evaluates one by one."""
    from eo.data import temporal_dataset as T

    root_dir = MULTIMODAL_DATASETS["terramesh_temporal"]["root_dir"]
    if want == "train":
        return T.build_train(cfg, root_dir)
    single = _build_terramesh(cfg, cfg.get("multimodal", {}), root_dir, want="eval",
                              max_length=T.TemporalConfig.from_cfg(cfg).single_max_length)
    return T.build_eval(cfg, root_dir, single)


def load_eval_dataset_from_config(cfg):
    """The held-out evaluation dataset, or None if this run has no split.

    Separate from load_dataset_from_config rather than returning a pair: the
    CLEVR path has no eval split and every existing caller expects exactly one
    dataset back. The temporal stage returns a dict of two named sets.
    """
    dataset_name = [ds.strip() for ds in cfg.dataset.split(',')]
    if dataset_name == ["ben_multimodal"]:
        return _build_ben(cfg, want="eval")
    if dataset_name == ["terramesh_temporal"]:
        return _build_temporal(cfg, want="eval")
    if dataset_name == ["geobench_seg"]:
        from eo.data.seg_dataset import build as build_seg
        return build_seg(cfg, want="eval")
    if dataset_name == ["terramesh_map"]:
        from eo.data.map_mix_dataset import build_eval as build_map_eval
        return build_map_eval(cfg)
    if dataset_name == ["thread1_mix"]:
        from eo.data.thread1_mix import build_eval as build_thread1_eval
        return build_thread1_eval(cfg)
    if len(dataset_name) != 1 or dataset_name[0] != "terramesh_multimodal":
        return None
    mm_cfg = cfg.get("multimodal", {})
    return _build_terramesh(
        cfg, mm_cfg, MULTIMODAL_DATASETS["terramesh_multimodal"]["root_dir"], want="eval"
    )


def load_dataset_from_config(cfg):
    dataset_name = [ds.strip() for ds in cfg.dataset.split(',')]

    # Multimodal branch is ours
    if all(ds in MULTIMODAL_DATASETS for ds in dataset_name):
        if len(dataset_name) > 1:
            raise ValueError("Multimodal datasets cannot be combined via comma-separated list.")
        ds_name = dataset_name[0]
        ds_cfg = MULTIMODAL_DATASETS[ds_name]

        mm_cfg = cfg.get("multimodal", {})

        # EO branch: tokenized TerraMesh. Different storage model (one
        # memory-mapped matrix per modality, presence masks, no augmentations,
        # no text), shared sequence assembly.
        if ds_name == "terramesh_multimodal":
            return _build_terramesh(cfg, mm_cfg, ds_cfg["root_dir"], want="train")
        if ds_name == "ben_multimodal":
            return _build_ben(cfg, want="train")
        if ds_name == "terramesh_temporal":
            return _build_temporal(cfg, want="train")
        if ds_name == "geobench_seg":
            if (cfg.get("replay") or {}).get("enable"):
                # A2 Step 4.6, candidate RP: TerraMesh's own sequences replayed in every step (eo/data/seg_replay_dataset.py)
                from eo.data.seg_replay_dataset import build_train as build_seg_replay
                return build_seg_replay(cfg)
            from eo.data.seg_dataset import build as build_seg
            return build_seg(cfg, want="train")
        if ds_name == "terramesh_map":
            from eo.data.map_mix_dataset import build_train as build_map_train
            return build_map_train(cfg)
        if ds_name == "thread1_mix":
            from eo.data.thread1_mix import build_train as build_thread1_train
            return build_thread1_train(cfg)

        active_modalities = list(mm_cfg.get("active_modalities", ["tok_rgb@256"]))
        modality_order = mm_cfg.get("modality_order", "fixed")
        sample_from_k = mm_cfg.get("sample_from_k_augmentations", 10)
        text_tokenizer_path = mm_cfg.get("text_tokenizer_path", "gpt2")
        text_max_length = mm_cfg.get("text_max_length", 64)
        shuffle_image_patches = mm_cfg.get("shuffle_image_patches", False)

        return MultimodalTokenizedDataset(
            root_dir=ds_cfg["root_dir"],
            split=mm_cfg.get("split", "train"),
            active_modalities=active_modalities,
            max_length=cfg.max_length,
            modality_order=modality_order,
            sample_from_k_augmentations=sample_from_k,
            text_tokenizer_path=text_tokenizer_path,
            text_max_length=text_max_length,
            shuffle_image_patches=shuffle_image_patches,
        )


    raise ValueError(
        f"Unknown dataset(s): {dataset_name}. "
        f"Known: {list(MULTIMODAL_DATASETS.keys())}"
    )