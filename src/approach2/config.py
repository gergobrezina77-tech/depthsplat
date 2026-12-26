from dataclasses import dataclass, field

from dacite import Config, from_dict
from omegaconf import DictConfig, OmegaConf


@dataclass
class Approach2Cfg:
    k_min: float = 0.01
    k_max: float = 1.0
    temperature: float = 1.0
    head_channels: list[int] = field(default_factory=lambda: [32, 64, 96, 128])
    eval_budgets: list[float] = field(
        default_factory=lambda: [0.05, 0.1, 0.25, 0.5, 1.0]
    )
    eval_methods: list[str] = field(
        default_factory=lambda: ["score", "random", "opacity"]
    )
    head_ckpt: str | None = None
    val_root: str = "/mnt/hdd/depthsplat/datasets/re10k_heldout10"
    val_index_path: str = "assets/evaluation_index_a2_val10.json"
    save_grids: bool = False  # eval: write GT vs. method x budget image grids
    head_mode: str = "score"  # "score" or "refine"
    head_arch: str = "unet"  # "unet" or "transformer" (transformer needs refine mode)
    precision: str = "32"  # "32" or "16-mixed"
    accumulate_grad_batches: int = 1  # batches per optimizer step
    logger: str = "tensorboard"  # "tensorboard", "wandb" or "both"
    head_norm: bool = False  # GroupNorm in every head double conv (False = checkpoints before 2026-11-26)
    down_norm: bool = False  # U-Net head: GroupNorm after every stride-2 conv (False = checkpoints before 2026-12-25)
    adam_eps: float = 1e-8  # AdamW eps; 1e-6 caps the steps of weights with tiny gradients
    val_image_scene: str | None = None  # val comparison image: scene, None = first val scene, "random" = random each val
    val_image_every: int = 0  # optimizer steps between val comparison images; 0 = every validation
    max_offset: float = 0.0  # refine mode, free means: camera-space offset bound as a fraction of depth (0 = on the ray)


def load_approach2_cfg(cfg_dict: DictConfig) -> Approach2Cfg:
    # Reads the `approach2:` key; missing key falls back to defaults.
    sub = cfg_dict.get("approach2", None)
    data = {} if sub is None else OmegaConf.to_container(sub, resolve=True)
    if "precision" in data:
        data["precision"] = str(data["precision"])  # Hydra parses precision=32 as int
    cfg = from_dict(Approach2Cfg, data, config=Config(strict=True))
    if cfg.head_mode not in ("score", "refine"):
        raise ValueError(f"approach2.head_mode must be score or refine, got {cfg.head_mode!r}")
    if cfg.head_arch not in ("unet", "transformer"):
        raise ValueError(f"approach2.head_arch must be unet or transformer, got {cfg.head_arch!r}")
    if cfg.head_arch == "transformer" and cfg.head_mode != "refine":
        raise ValueError("approach2.head_arch=transformer requires approach2.head_mode=refine")
    if cfg.precision not in ("32", "16-mixed"):
        raise ValueError(f"approach2.precision must be 32 or 16-mixed, got {cfg.precision!r}")
    if cfg.max_offset < 0:
        raise ValueError(f"approach2.max_offset must be >= 0, got {cfg.max_offset}")
    if cfg.max_offset > 0 and cfg.head_mode != "refine":
        raise ValueError("approach2.max_offset > 0 requires approach2.head_mode=refine")
    if cfg.logger not in ("tensorboard", "wandb", "both"):
        raise ValueError(f"approach2.logger must be tensorboard, wandb or both, got {cfg.logger!r}")
    return cfg
