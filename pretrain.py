"""
Training entry point for MoR vision and multimodal pretraining.

All the config files used with this script are in this folder:
    conf/pretrain_vision/

This script is used by scripts/pretrain.sh: please launch all your trainings from pretrain.sh,
not directly from this script.

Main outputs:
    SAVE_DIR/pretrain/<cfg.output_dir>/

Notes:
    Paths are resolved through .env, environment variables, and paths.py.
"""

import os
os.environ["HYDRA_FULL_ERROR"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Auto-load <repo>/.env into os.environ so Hydra's ${oc.env:...} interpolation
# and paths.py can see it. Must run before the paths import below.
from util.env import load_dotenv
from util.seeding import set_global_seed

load_dotenv()

from paths import SAVE_DIR, PROJECT_ROOT, HF_CACHE_DIR

os.environ["HF_HOME"] = HF_CACHE_DIR


import string

import random
import hydra
import torch
from omegaconf import DictConfig, open_dict
from transformers import TrainingArguments, Trainer


# Workaround for transformers 4.52.4: save_pretrained references DTensor
# without importing it in single-GPU contexts. Patch it in.
try:
    from torch.distributed.tensor import DTensor
except ImportError:
    class DTensor: pass
import transformers.modeling_utils
transformers.modeling_utils.DTensor = DTensor

from lm_dataset.load_dataset import load_dataset_from_config, load_eval_dataset_from_config, MULTIMODAL_DATASETS
from lm_dataset.modality_registry import assert_vocab_size, is_eo
from model.util import load_model_from_config
from model.sharing_strategy import SHARING_STRATEGY
from util.config import preprocess_config
from util.tokenizer import load_tokenizer_from_config 
from util.trainer_pt import MoRTrainer, EOTrainer
from util.callback import FixedStoppingCallback, ScalingLawsSaveCallback, MultimodalVisionEvalCallback
from util.misc import print_trainable_parameters, get_latest_checkpoint_path, print_rank_zero, get_launcher_type; print_rank_zero()

@hydra.main(config_path="conf/pretrain_vision", config_name="rgb_single_training/smoke_50steps", version_base=None)
def main(cfg: DictConfig):
    # EO runs: one process seeing several cards would get nn.DataParallel and a batch
    # divided for the wrong device count, silently. Multi-GPU is torchrun only
    # (train_eo.sh --gpus N); see eo/train/distributed.py. Before preprocess_config,
    # which divides the batch by torch.cuda.device_count().
    if is_eo(cfg):
        from eo.train.distributed import check_launch
        check_launch(torch.cuda.device_count(), os.environ)

    # Resolve derived config fields and normalize Hydra config before use.
    cfg = preprocess_config(cfg)

    if cfg.wandb and cfg.get("wandb_run_id") is None:
        characters = string.ascii_letters + string.digits
        with open_dict(cfg):
            cfg.wandb_run_id = "".join(random.choices(characters, k=8))
        print(f"Auto-generated wandb_run_id: {cfg.wandb_run_id}")
                
    # wandb settings
    if cfg.get("wandb"):
        os.environ["WANDB_ENTITY"] = cfg.wandb_entity # name your W&B team
        os.environ["WANDB_PROJECT"] = cfg.wandb_project # name your W&B project
        if cfg.get("wandb_watch") is not None:
            os.environ["WANDB_WATCH"] = cfg.get("wandb_watch")
        os.environ ["WANDB_RESUME"] = "allow"
        os.environ["WANDB_RUN_ID"] = cfg.wandb_run_id
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        if "WANDB_MODE" not in os.environ:
            os.environ["WANDB_MODE"] = cfg.get("wandb_mode", "online")
        if os.environ["WANDB_MODE"] == "offline":
            # setdefault: a launcher's WANDB_DIR (eo/train/preflight.py checks it) must win
            os.environ.setdefault("WANDB_DIR", PROJECT_ROOT)
        os.environ["WANDB_SAVE_CODE"] = "false"
        os.environ["WANDB_LOG_MODEL"] = "false"
        
    set_global_seed(
        cfg.get("seed"),
        deterministic_cuda=cfg.get("deterministic_cuda", False),
    )

    launcher_type = get_launcher_type()
    
    print("Loading tokenizers...")
    # Load tokenizer early so tokenizer-related errors fail before training starts
    tokenizer = load_tokenizer_from_config(cfg)

    print("Loading dataset...")
    train_dataset = load_dataset_from_config(cfg)
    if (cfg.get("rl") or {}).get("samples"):
        # Paper C flagship 2, M1's RL18: a fixed set of training patches, before the epoch callback reads the epoch size
        from eo.rl.maps import restrict_samples
        restrict_samples(train_dataset, str(cfg.rl.samples), sha256=cfg.rl.get("samples_sha256", None))
    # Held-out evaluation split (Phase 3 D3.1/D3.2). None unless the EO config
    # names one via multimodal.eval_split, so the CLEVR path is untouched.
    eval_dataset = load_eval_dataset_from_config(cfg)
    if eval_dataset is not None:
        sizes = ({k: len(v) for k, v in eval_dataset.items()} if isinstance(eval_dataset, dict)
                 else len(eval_dataset))
        print(f"Eval split: {sizes} held-out items "
              f"(train: {len(train_dataset)})")
    # A micro-batch dataset (the temporal stage) serves one batch per index and brings the collator
    # that unwraps it. None everywhere else, which is HF's default collator.
    data_collator = getattr(train_dataset, "collate_fn", None)
    if cfg.resume_from_checkpoint:
        latest_checkpoint = get_latest_checkpoint_path(
            cfg, resume_step=cfg.resume_step if ("resume_step" in cfg and cfg.resume_step is not None) else None,
        )
        dataset_state_path = os.path.join(str(latest_checkpoint), "dataset.pt")
        if hasattr(train_dataset, "load_state_dict") and os.path.isfile(dataset_state_path):
            train_dataset.load_state_dict(torch.load(dataset_state_path))
        else:
            print("Skipping dataset state restore (map-style dataset or missing dataset.pt).")


    print ("Loading models...")
    # Check vocab_size against the registry BEFORE building the model: the
    # embedding table is the largest tensor in the model, and a mismatch here is
    # not reliably fatal later (too small raises far from the cause; too large
    # just carries dead rows and a wrong ln(V) baseline). No-op when the config
    # has no explicit model_config.vocab_size.
    _expected_vocab = assert_vocab_size(cfg)
    if _expected_vocab is not None:
        print(f"vocab_size checked against registry: {_expected_vocab}")

    # Build the base model first, then apply recursive parameter sharing,
    # optional KV-sharing settings, and finally MoR router transformations.
    model = load_model_from_config(cfg)
    
    if cfg.recursive.get("enable"):        
        model, lora_init_dict = SHARING_STRATEGY[cfg.model](cfg, model)
    
    if "kv_sharing" in cfg and cfg.kv_sharing.get("enable"):
        model.set_kv_sharing_config(cfg)
    if "mor" in cfg and cfg.mor.get("enable"):         
        # MoR models need a custom trainer for router-specific losses/logging.   
        if cfg.mor.type == "expert":
            model.transform_layer_to_mor_expert(cfg)
        elif cfg.mor.type == "token":
            model.transform_layer_to_mor_token(cfg)
        else:
            raise ValueError(f"Unknown MoR type {cfg.mor.type}.")
        
    # Phase 6: start from an EXTENDED pretrained checkpoint (BEN ids appended), then apply
    # the fine-tuning regime (full / LoRA). Not a resume: fresh optimizer and scheduler, a
    # strict load, and the extension's identity artifact verified (eo/finetune/init.py).
    finetune_report = None
    if cfg.get("finetune") and (cfg.finetune.get("init_from") or cfg.finetune.get("regime") == "scratch"):
        from eo.finetune.init import init_from
        finetune_report = init_from(model, cfg)
        print(f"finetune: {finetune_report}")
    if (cfg.get("seg_head") or {}).get("enable"):
        # A2 Step 4.2, Route C: a U-Net head on the hidden states of a doubled S2 block (eo/finetune/seg_head.py).
        if finetune_report is None:
            raise ValueError("seg_head needs a fine-tune init (finetune.init_from with regime lora)")
        from eo.finetune.seg_head import wrap_model
        model, seg_head_report = wrap_model(model, cfg, finetune_report)
        print(f"seg_head: {seg_head_report}")

    # CLEVR-initialised vanilla (2026-10-27): the CLEVR vanilla model's body under a fresh EO
    # embedding table, converted and verified offline (eo/scripts/convert_clevr_init.py).
    # Stage 1 freezes the body, here, before the Trainer builds its optimizer; stage 2 starts
    # from stage 1's final checkpoint, handoff checked. Not a resume (eo/train/clevr_init.py).
    pretrain_init_report = None
    if cfg.get("pretrain_init") is not None:
        from eo.train.clevr_init import pretrain_init
        pretrain_init_report = pretrain_init(model, cfg)
        print(f"pretrain_init: {pretrain_init_report}")

    print_trainable_parameters(model)
        
    report_to = []
    if cfg.wandb:
        report_to.append("wandb")
    if cfg.tensorboard:
        report_to.append("tensorboard")
    
    train_args = TrainingArguments(
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine_with_min_lr"),
        lr_scheduler_kwargs=dict(cfg.get("lr_scheduler_kwargs", {"min_lr_rate": 0.1,})),
        learning_rate=cfg.learning_rate,
        adam_beta1=cfg.adam_beta1,
        adam_beta2=cfg.adam_beta2,
        weight_decay=cfg.weight_decay,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        output_dir=os.path.join(SAVE_DIR, "pretrain", cfg.output_dir),
        max_steps=cfg.num_train_steps,
        warmup_steps=cfg.num_warmup_steps,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        # ⚠ safetensors cannot serialize SHARED storage, and recursive parameter
        # sharing is exactly that: every block_list entry is a literal alias of
        # one tensor, so save_pretrained raises
        #   "The weights trying to be saved contained shared tensors ..."
        # The condition used to be launcher-based alone, which meant any
        # non-accelerate launch of a recursive model trained fine and then died
        # at its FIRST checkpoint -- after the training time was already spent.
        # Found on the first EO smoke run, 2026-09-20.
        save_safetensors=False if (
            launcher_type == "accelerate"
            or cfg.recursive.get("enable")
            or ("mor" in cfg and cfg.mor.get("enable"))
        ) else True,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        gradient_checkpointing=cfg.gradient_checkpointing,
        max_grad_norm=cfg.max_grad_norm,
        dataloader_num_workers=cfg.dataloader_num_workers,
        # Micro-batches each worker keeps ready (torch's default 2 when None). The Trainer fetches a whole
        # step's micro-batches before it runs any (get_batch_samples), so with 4 workers and 2 each only 8
        # of the temporal stage's 30 per rank are ready when a step begins (A1 Step 8). Timing only: which
        # worker builds which batch, and so the data, does not depend on it.
        dataloader_prefetch_factor=cfg.get("dataloader_prefetch_factor") if cfg.dataloader_num_workers else None,
        bf16=cfg.precision == "bf16",
        fp16=cfg.precision == "fp16",
        overwrite_output_dir=True,
        report_to=report_to,
        run_name=cfg.wandb_run_name,
        logging_dir=cfg.tensorboard_dir,
        deepspeed=cfg.deepspeed if launcher_type == "deepspeed" else None,
        log_on_each_node=False,
        seed=cfg.get("seed", 42),
        data_seed=cfg.get("seed", 42),
        # ⚠ MUST be False. With the default True, Trainer.get_train_dataloader
        # wraps the collator in RemoveColumnsCollator for any dataset that is not
        # a datasets.Dataset -- ours are plain torch Datasets -- and that strips
        # every key absent from model.forward()'s signature. `modality_ids` is
        # exactly such a key: it is carried for per-modality loss logging and is
        # deliberately popped before the forward.
        #
        # The failure is silent. No warning, no error: modality_ids simply never
        # reaches compute_loss, per_modality_loss stays empty, and the
        # `loss_<modality>` entries are absent from every log line. Measured on
        # the first EO smoke run (2026-09-20), where 30 steps trained cleanly and
        # logged no per-modality loss at all. Those numbers feed Phase 5.
        remove_unused_columns=False,
        # Evaluation on the held-out split. Off unless a split is configured,
        # which keeps the CLEVR path and the Phase 2 smoke path unchanged.
        #
        # ⚠ prediction_loss_only=True is not an optimization, it is required
        # here: the eval logits are (B, 1048, 87556), and letting HF gather and
        # concatenate them across the eval set would need hundreds of GB. The
        # per-modality eval CE is accumulated inside compute_loss instead, so
        # nothing is lost by discarding them (MoRTrainer.evaluate).
        # ⚠ Every one of these is gated on eval_dataset, eval_on_start
        # included. A null multimodal.eval_split is legitimate -- it means "no
        # held-out evaluation", the Phase 2 behaviour, and preflight passes it
        # -- but eval_on_start=true against no eval_dataset raises
        # "Trainer: evaluation requires an eval_dataset" at step 0, after
        # preflight has already said the run is good to go.
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=cfg.get("eval_steps", 2000) if eval_dataset is not None else None,
        per_device_eval_batch_size=cfg.get(
            "per_device_eval_batch_size", cfg.per_device_train_batch_size
        ),
        prediction_loss_only=True,
        eval_on_start=bool(cfg.get("eval_on_start", False)) and eval_dataset is not None,
    )
    
    callbacks = []
    fixed_save_steps = cfg.fixed_save_steps if ("fixed_save_steps" in cfg and cfg.fixed_save_steps) else None
    if cfg.stop_steps is not None:
        callbacks.append(FixedStoppingCallback(cfg.stop_steps))
    ds_names = [ds.strip() for ds in cfg.dataset.split(',')]
    if all(ds in MULTIMODAL_DATASETS for ds in ds_names):
        # Map-style dataset; no per-iteration state to save. Resume restarts at epoch boundary.
        if cfg.get("vision_eval") and cfg.vision_eval.get("enable"):
            callbacks.append(MultimodalVisionEvalCallback(cfg))


    if fixed_save_steps is not None:
        callbacks.append(ScalingLawsSaveCallback(fixed_save_steps,))
    if cfg.get("fixed_eval_steps") and eval_dataset is not None:
        # Extra held-out evals at fixed steps, for learning curves dense where they move (eo/train/fixed_eval.py).
        from eo.train.fixed_eval import FixedEvalCallback
        callbacks.append(FixedEvalCallback(cfg.fixed_eval_steps))
    if (cfg.get("plateau_stop") or {}).get("enable"):
        # A2 Step 4.1: the held-out CE's plateau starts the decay, then the run stops (eo/train/plateau_stop.py).
        if eval_dataset is None:
            raise ValueError("plateau_stop.enable needs an eval set")
        from eo.train.plateau_stop import PlateauStopCallback
        callbacks.append(PlateauStopCallback(cfg))
    if hasattr(train_dataset, "epoch_callback"):
        # The temporal stage takes its epoch from global_step // steps_per_epoch: SetEpochCallback
        # rounds state.epoch, which names the next epoch on a resume past mid-epoch (A1 finding 18).
        callbacks.append(train_dataset.epoch_callback())
    elif hasattr(train_dataset, "set_epoch"):
        # BEN draws each example's input set from (seed, epoch, row); HF calls on_epoch_begin
        # before it spawns the epoch's dataloader workers, so they see the new epoch.
        from util.callback import SetEpochCallback
        callbacks.append(SetEpochCallback(train_dataset))
    if finetune_report is not None:
        import json
        from omegaconf import OmegaConf
        os.makedirs(train_args.output_dir, exist_ok=True)
        with open(os.path.join(train_args.output_dir, "finetune_init.json"), "w") as fh:
            json.dump(finetune_report, fh, indent=2)
        OmegaConf.save(cfg, os.path.join(train_args.output_dir, "finetune_config.yaml"))
    if pretrain_init_report is not None and int(os.environ.get("RANK", "0")) == 0:
        # Stage 2's handoff check reads stage 1's record; a resume must match its own.
        from eo.train.clevr_init import write_record
        write_record(train_args.output_dir, pretrain_init_report)
    if getattr(train_dataset, "data_settings", None) is not None and int(os.environ.get("RANK", "0")) == 0:
        # The temporal stage records what defines its data; a resume that would change it is refused.
        from eo.data.temporal_dataset import write_data_record
        write_data_record(train_args.output_dir, train_dataset.data_settings)
        
    if "mor" in cfg and cfg.mor.get("enable"):
        trainer = MoRTrainer(model=model, args=train_args, train_dataset=train_dataset,
                             eval_dataset=eval_dataset, callbacks=callbacks, cfg=cfg,
                             data_collator=data_collator,)
    elif is_eo(cfg):
        # ⚠ The recursion-OFF arm. A stock Trainer logs `loss` and `eval_loss`
        # and nothing per modality, because per-modality loss lived inside
        # MoRTrainer and pretrain.py only builds that when mor.enable is true.
        # The two-arm comparison is read off exactly the quantity arm B would
        # not have produced. EOTrainer adds the logging and nothing else --
        # the loss itself is still the stock Trainer's (Phase 3 Step 5, D3.6).
        trainer_cls = EOTrainer
        if (cfg.get("seg_head") or {}).get("enable"):
            from eo.finetune.seg_head import SegHeadTrainer as trainer_cls    # A2 Route C: the head's own LR group
        if (cfg.get("rl") or {}).get("enable"):
            from eo.rl.trainer import RLTrainer as trainer_cls    # Paper C flagship 2: online RLOO (docs: paper_c_rl)
            if str(cfg.rl.get("task", "ben") or "ben") == "maps":
                from eo.rl.map_trainer import MapRLTrainer as trainer_cls    # M1: the map reward (paper_c_rl §5)
        loss_kw = {}
        if ((cfg.get("ben") or {}).get("output", None) or "set") == "mil":
            # A4's P-M (docs/plans/a4_ben_v2_design.md): a pooled loss over aligned cells; every other run keeps HF's own
            from eo.data.ben_design import compute_loss_func
            loss_kw["compute_loss_func"] = compute_loss_func(cfg)
        trainer = trainer_cls(model=model, args=train_args, train_dataset=train_dataset,
                              eval_dataset=eval_dataset, callbacks=callbacks, cfg=cfg,
                              data_collator=data_collator, **loss_kw)
    else:
        # CLEVR and anything else: untouched.
        trainer = Trainer(model=model, args=train_args, train_dataset=train_dataset,
                          eval_dataset=eval_dataset, callbacks=callbacks,
                          data_collator=data_collator,)
    
    train_result = trainer.train(
        resume_from_checkpoint=cfg.resume_from_checkpoint
    )
    metrics = train_result.metrics
    trainer.log_metrics("pretrain", metrics)
    trainer.save_metrics("pretrain", metrics)
    trainer.save_state()
    trainer.save_model()
    
    if cfg.get("relaxation") and cfg.relaxation.get("enable"):
        trainer.model.base_model.model.save_pretrained(train_args.output_dir, safe_serialization=False)
    
    
if __name__ == "__main__":
    main()