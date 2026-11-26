import os
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import LightningModule
from pytorch_lightning.loggers import Logger, WandbLogger

from ..approach1.tb_logger import TensorBoardImageLogger
from .config import Approach2Cfg


def build_loggers(cfg_dict: DictConfig, a2_cfg: Approach2Cfg, output_dir: Path) -> list[Logger]:
    # TensorBoard stays first: Lightning's `trainer.logger` is the first logger.
    loggers: list[Logger] = []
    if a2_cfg.logger in ("tensorboard", "both"):
        tb = TensorBoardImageLogger(
            save_dir=output_dir, name="tensorboard", version="", default_hp_metric=False,
        )
        # "Custom Scalars" tab: training and validation loss in one chart.
        tb.experiment.add_custom_scalars({"loss": {"train vs val": ["Multiline", ["loss/train", "loss/val"]]}})
        loggers.append(tb)
    if a2_cfg.logger in ("wandb", "both"):
        wb = cfg_dict.wandb
        tags = [*(wb.get("tags") or []), "a2", a2_cfg.head_mode, f"{cfg_dict.dataset.view_sampler.num_context_views}v"]
        loggers.append(WandbLogger(
            entity=wb.entity,
            project=wb.project,
            name=output_dir.name,
            save_dir=output_dir,
            mode=os.environ.get("WANDB_MODE", wb.mode),  # env wins, so WANDB_MODE=disabled always stops uploads
            tags=tags,
            log_model=False,
            id=wb.id,
            resume="allow" if wb.id else None,
        ))
    params = OmegaConf.to_container(cfg_dict, resolve=True)
    for logger in loggers:
        logger.log_hyperparams(params)
    return loggers


def log_image_all(module: LightningModule, key: str, images: list, step: int, caption: list[str] | None = None) -> None:
    # `module.logger` is only the first logger; send images to every one.
    for logger in module.loggers:
        logger.log_image(key, images, step=step, caption=caption)
