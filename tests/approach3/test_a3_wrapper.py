from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra

from src.approach2.build import build_wrapper_a2, check_head_mode
from src.approach3.head import TransformerHead
from src.global_cfg import set_cfg

ROOT = Path("/mnt/hdd/depthsplat/datasets/re10k_overfit5")
CONFIG_PATH = "../../config"  # relative to this file

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _build(rung: str):
    GlobalHydra.instance().clear()
    with initialize(version_base=None, config_path=CONFIG_PATH):
        cfg_dict = compose(
            config_name="main",
            overrides=[
                "+experiment=re10k",
                "+approach2=re10k_small",
                f"+approach3={rung}",
                "dataset.view_sampler.num_context_views=2",
                f"dataset.roots=[{ROOT}]",
                "data_loader.train.batch_size=1",
                "data_loader.train.num_workers=0",
                "data_loader.train.persistent_workers=false",
            ],
        )
    set_cfg(cfg_dict)
    wrapper, data_module, _, a2_cfg = build_wrapper_a2(cfg_dict)
    wrapper.cuda().train()
    batch = next(iter(data_module.train_dataloader()))
    batch = wrapper.transfer_batch_to_device(batch, torch.device("cuda"), 0)
    return wrapper, wrapper.data_shim(batch), a2_cfg


@pytest.fixture(scope="module")
def built():
    wrapper, batch, a2_cfg = _build("r3")
    yield wrapper, batch, a2_cfg
    GlobalHydra.instance().clear()


@pytest.fixture(scope="module")
def built_r0():
    wrapper, batch, _ = _build("r0")
    yield wrapper, batch
    GlobalHydra.instance().clear()


def test_only_head_trainable(built):
    wrapper, _, _ = built
    names = {n.split(".")[0] for n, p in wrapper.named_parameters() if p.requires_grad}
    assert names == {"score_head"}
    assert isinstance(wrapper.score_head, TransformerHead)


def test_scores_needs_k(built):
    wrapper, batch, _ = built
    assert wrapper.head_takes_k
    with pytest.raises(ValueError, match="k"):
        wrapper.scores(batch)


def test_untrained_equals_frozen(built):
    wrapper, batch, _ = built
    with torch.no_grad():
        got = wrapper.scores(batch, k=0.5)[0]
        ref = wrapper.frozen_gaussians(batch)
    for name in ("means", "covariances", "opacities"):
        assert torch.allclose(getattr(got, name), getattr(ref, name)), name


def test_kwargs_not_stale(built):
    wrapper, batch, _ = built
    with torch.no_grad():
        wrapper.scores(batch, k=0.5)
    assert wrapper.refine_hook.head_kwargs == {}


def test_checkpoint_roundtrip(built):
    wrapper, _, a2_cfg = built
    checkpoint = {"state_dict": wrapper.state_dict()}
    wrapper.on_save_checkpoint(checkpoint)
    assert checkpoint["a2_head_arch"] == "transformer"
    assert checkpoint["a3_head_cfg"] == asdict(wrapper.a3_cfg)
    check_head_mode(checkpoint, a2_cfg, wrapper.a3_cfg, "x")


def test_unet_scores_without_k(built_r0):
    wrapper, batch = built_r0
    assert not wrapper.head_takes_k
    with torch.no_grad():
        gaussians, s = wrapper.scores(batch)
    assert torch.isfinite(s).all()
