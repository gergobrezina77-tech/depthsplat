import json
import warnings
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

from ..global_cfg import set_cfg
from .build import build_wrapper_a2, check_head_mode, trainer_precision_kwargs
from .loggers import build_loggers
from .val_data import build_val_loader


@hydra.main(version_base=None, config_path="../../config", config_name="main")
def train(cfg_dict: DictConfig) -> None:
    if cfg_dict.checkpointing.pretrained_model is None:
        raise ValueError("train needs checkpointing.pretrained_model (else random init)")
    set_cfg(cfg_dict)
    output_dir = Path(cfg_dict.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg_dict.seed)
    # build_wrapper_a2 already freezes everything except score_head.*.
    wrapper, data_module, cfg, a2_cfg = build_wrapper_a2(cfg_dict)

    n_train = sum(p.numel() for p in wrapper.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in wrapper.parameters())
    print(f"Trainable params: {n_train:,} / {n_total:,}")

    # Lightning counts an int val_check_interval in training batches; ours counts optimizer steps.
    val_check_interval = cfg.trainer.val_check_interval
    if isinstance(val_check_interval, int):
        val_check_interval *= a2_cfg.accumulate_grad_batches

    callbacks = [
        LearningRateMonitor("step", True),
        ModelCheckpoint(
            output_dir / "checkpoints",
            every_n_train_steps=cfg.checkpointing.every_n_train_steps,
            save_top_k=cfg.checkpointing.save_top_k,
            monitor="info/global_step",
            mode="max",
        ),
    ]
    for cb in callbacks:
        cb.CHECKPOINT_EQUALS_CHAR = "_"

    trainer = Trainer(
        max_epochs=-1,
        accelerator="gpu",
        devices=1,
        logger=build_loggers(cfg_dict, a2_cfg, output_dir),
        callbacks=callbacks,
        val_check_interval=val_check_interval,
        check_val_every_n_epoch=None,
        enable_progress_bar=True,
        log_every_n_steps=10,  # Lightning default 50 hides train curves on short runs
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        accumulate_grad_batches=a2_cfg.accumulate_grad_batches,
        max_steps=cfg.trainer.max_steps,
        num_sanity_val_steps=cfg.trainer.num_sanity_val_steps,
        **trainer_precision_kwargs(a2_cfg.precision),
    )
    val_loader = build_val_loader(cfg_dict, a2_cfg.val_root, a2_cfg.val_index_path)
    if cfg.checkpointing.load is not None:
        resume = torch.load(cfg.checkpointing.load, map_location="cpu")
        check_head_mode(resume, a2_cfg.head_mode, a2_cfg.head_norm, str(cfg.checkpointing.load))
    # Resume (optimizer state included) from a Lightning checkpoint, as upstream.
    trainer.fit(
        wrapper,
        train_dataloaders=data_module.train_dataloader(),
        val_dataloaders=val_loader,
        ckpt_path=cfg.checkpointing.load,
    )
    # Per-process peak (not nvidia-smi) is the memory measure.
    (output_dir / "peak_memory_train.json").write_text(json.dumps({
        "max_memory_allocated": torch.cuda.max_memory_allocated(),
        "max_memory_reserved": torch.cuda.max_memory_reserved(),
    }))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    torch.set_float32_matmul_precision("high")
    train()
