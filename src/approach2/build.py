from dataclasses import asdict

import torch
from omegaconf import DictConfig
from pytorch_lightning.plugins.precision import MixedPrecision

from ..approach1.freeze import freeze_all_but
from ..approach3.config import TransformerHeadCfg, load_approach3_cfg
from ..config import RootCfg, load_typed_root_config
from ..dataset.data_module import DataModule
from ..loss import get_losses
from ..misc.step_tracker import StepTracker
from ..model.decoder import get_decoder
from ..model.encoder import get_encoder
from .config import Approach2Cfg, load_approach2_cfg
from .model_wrapper_a2 import PREFIX, ModelWrapperA2


def check_head_mode(
    ckpt: dict, a2_cfg: Approach2Cfg, a3_cfg: TransformerHeadCfg | None, path: str
) -> None:
    # Checkpoints written before refine mode have no "a2_head_mode" key and are score-mode;
    # those written before head_norm have no "a2_head_norm" key and no norm.
    head_mode, head_norm = a2_cfg.head_mode, a2_cfg.head_norm

    # Checkpoints written before the transformer head have no "a2_head_arch" key and are U-Net.
    ckpt_arch = ckpt.get("a2_head_arch", "unet")
    if ckpt_arch != a2_cfg.head_arch:
        raise ValueError(
            f"Head checkpoint {path} was trained with head_arch={ckpt_arch!r}, "
            f"but head_arch={a2_cfg.head_arch!r} was requested"
        )
    ckpt_mode = ckpt.get("a2_head_mode", "score")
    if ckpt_mode != head_mode:
        raise ValueError(
            f"Head checkpoint {path} was trained in head_mode={ckpt_mode!r}, "
            f"but head_mode={head_mode!r} was requested"
        )
    ckpt_norm = ckpt.get("a2_head_norm", False)
    if ckpt_norm != head_norm:
        raise ValueError(
            f"Head checkpoint {path} was trained with head_norm={ckpt_norm}, "
            f"but head_norm={head_norm} was requested (set approach2.head_norm={str(ckpt_norm).lower()})"
        )

    # Checkpoints written before down_norm have no "a2_down_norm" key and no norm after the stride-2 convs.
    ckpt_down = ckpt.get("a2_down_norm", False)
    if ckpt_down != a2_cfg.down_norm:
        raise ValueError(
            f"Head checkpoint {path} was trained with down_norm={ckpt_down}, "
            f"but down_norm={a2_cfg.down_norm} was requested (set approach2.down_norm={str(ckpt_down).lower()})"
        )

    # Checkpoints written before free means have no "a2_max_offset" key: their means stayed on the ray.
    ckpt_offset = ckpt.get("a2_max_offset", 0.0)
    if ckpt_offset != a2_cfg.max_offset:
        raise ValueError(
            f"Head checkpoint {path} was trained with max_offset={ckpt_offset}, "
            f"but max_offset={a2_cfg.max_offset} was requested"
        )

    if a3_cfg is not None:
        ckpt_a3 = ckpt.get("a3_head_cfg", {})
        for name, value in asdict(a3_cfg).items():
            if ckpt_a3.get(name) != value:
                raise ValueError(
                    f"Head checkpoint {path} was trained with approach3.{name}={ckpt_a3.get(name)!r}, "
                    f"but approach3.{name}={value!r} was requested"
                )


def trainer_precision_kwargs(precision: str) -> dict:
    # Extra Trainer kwargs for approach2.precision; fp16 gets a small initial loss scale.
    if precision == "32":
        return {}
    return {"plugins": [MixedPrecision("16-mixed", "cuda", torch.amp.GradScaler("cuda", init_scale=2**10))]}


def build_wrapper_a2(
    cfg_dict: DictConfig,
) -> tuple[ModelWrapperA2, DataModule, RootCfg, Approach2Cfg]:
    # Mirrors src/approach1/build.py; DepthSplat is loaded from the pretrained checkpoint.
    cfg = load_typed_root_config(cfg_dict)
    a2_cfg = load_approach2_cfg(cfg_dict)
    a3_cfg = load_approach3_cfg(cfg_dict, required=True) if a2_cfg.head_arch == "transformer" else None
    enc_cfg = cfg.model.encoder
    if enc_cfg.supervise_intermediate_depth or not enc_cfg.return_depth:
        raise ValueError(
            "Approach 2 needs supervise_intermediate_depth=false and return_depth=true"
        )
    step_tracker = StepTracker()

    encoder, encoder_visualizer = get_encoder(enc_cfg)
    wrapper = ModelWrapperA2(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        encoder,
        encoder_visualizer,
        get_decoder(cfg.model.decoder, cfg.dataset),
        get_losses(cfg.loss),
        step_tracker,
        a2_cfg,
        a3_cfg=a3_cfg,
    )
    data_module = DataModule(cfg.dataset, cfg.data_loader, step_tracker, global_rank=0)

    state = torch.load(cfg.checkpointing.pretrained_model, map_location="cpu")
    if "state_dict" in state:
        state = state["state_dict"]
    result = wrapper.load_state_dict(state, strict=False)
    bad_missing = [k for k in result.missing_keys if not k.startswith(PREFIX)]
    if bad_missing or result.unexpected_keys:
        raise RuntimeError(
            f"Pretrained checkpoint mismatch: missing={bad_missing[:5]}, "
            f"unexpected={result.unexpected_keys[:5]}"
        )
    print(f"Loaded pretrained weights: {cfg.checkpointing.pretrained_model}")

    if a2_cfg.head_ckpt is not None:
        head_ckpt = torch.load(a2_cfg.head_ckpt, map_location="cpu")
        check_head_mode(head_ckpt, a2_cfg, a3_cfg, str(a2_cfg.head_ckpt))
        head_state = head_ckpt["state_dict"]
        head_state = {
            k[len(PREFIX):]: v for k, v in head_state.items() if k.startswith(PREFIX)
        }
        wrapper.score_head.load_state_dict(head_state, strict=True)
        print(f"Loaded score head: {a2_cfg.head_ckpt}")

    freeze_all_but(wrapper, [PREFIX])
    return wrapper, data_module, cfg, a2_cfg
