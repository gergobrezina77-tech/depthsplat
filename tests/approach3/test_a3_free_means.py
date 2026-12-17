from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf
from torch import nn

from src.approach2.build import build_wrapper_a2, check_head_mode
from src.approach2.config import Approach2Cfg
from src.approach2.refine import DepthCapture, RefineHook, refine_stats
from src.approach3.config import load_approach3_cfg
from src.approach3.head import TransformerHead
from src.global_cfg import set_cfg
from src.model.encoder.common.gaussian_adapter import GaussianAdapter, GaussianAdapterCfg

REPO = Path(__file__).parents[2]
SMALL = {"dim": 32, "heads": 4}  # CPU-sized; head dim 8


def a3_cfg(rung: str, **kw):
    sub = OmegaConf.to_container(OmegaConf.load(REPO / f"config/approach3/{rung}.yaml").approach3)
    return load_approach3_cfg(OmegaConf.create({"approach3": {**sub, **kw}}))


def test_max_offset_defaults_to_zero_and_rejects_negative():
    assert a3_cfg("r2").max_offset == 0.0
    with pytest.raises(ValueError, match="max_offset"):
        a3_cfg("r2", max_offset=-0.1)


def test_r2f_is_r2_plus_max_offset():
    r2, r2f = asdict(a3_cfg("r2")), asdict(a3_cfg("r2f"))
    assert r2f["max_offset"] == 0.1
    assert {k for k in r2 if r2[k] != r2f[k]} == {"max_offset"}


@pytest.mark.parametrize("max_offset,channels", [(0.0, 38), (0.1, 41)])
def test_head_channels_and_zero_init(max_offset, channels):
    head = TransformerHead(a3_cfg("r2", max_offset=max_offset, **SMALL))
    out = head(torch.randn(4, 38, 32, 48), k=0.3, num_views=2)
    assert out.shape == (4, channels, 32, 48)
    assert torch.equal(out[:, :-1], torch.zeros_like(out[:, :-1]))  # residual and offset start at 0


def test_hook_appends_bounded_offset():
    head_out = torch.randn(2, 41, 16, 16) * 5

    class Fixed(nn.Module):
        def forward(self, x, **kw):
            return head_out

    regressor, gaussian_head = nn.Identity(), nn.Conv2d(42, 37, 1)
    hook = RefineHook(gaussian_head, Fixed(), DepthCapture(regressor), max_offset=0.2)
    x = torch.randn(2, 42, 16, 16)
    x[:, 3] = torch.rand(2, 16, 16) + 0.5
    out = gaussian_head(regressor(x))
    raw, delta, score = hook.pop()
    assert out.shape == (2, 40, 16, 16)
    torch.testing.assert_close(out[:, :37], raw + head_out[:, :37])
    torch.testing.assert_close(out[:, 37:], 0.2 * torch.tanh(head_out[:, 37:40]))
    torch.testing.assert_close(score, head_out[:, 40:])
    torch.testing.assert_close(hook.last_offset, 0.2 * torch.tanh(head_out[:, 37:40]))
    assert out[:, 37:].abs().max() <= 0.2


def test_refine_stats_logs_offset():
    raw, delta = torch.zeros(1, 37, 4, 4), torch.zeros(1, 37, 4, 4)
    offset = torch.full((1, 3, 4, 4), -0.05)
    stats = refine_stats(raw, delta, 1e-3, 0.1, offset=offset)
    torch.testing.assert_close(stats["refine/offset_rel_abs"], torch.tensor(0.05))
    torch.testing.assert_close(stats["refine/offset_rel_max"], torch.tensor(0.05))
    assert "refine/offset_rel_abs" not in refine_stats(raw, delta, 1e-3, 0.1)


def _adapter_inputs(n=5):
    torch.manual_seed(0)
    angle = torch.tensor(0.7)
    c2w = torch.eye(4)
    c2w[:3, :3] = torch.tensor([
        [torch.cos(angle), 0.0, torch.sin(angle)], [0.0, 1.0, 0.0], [-torch.sin(angle), 0.0, torch.cos(angle)],
    ])
    c2w[:3, 3] = torch.tensor([1.0, 2.0, 3.0])
    k = torch.tensor([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    # Shapes as in the encoder: [b v r srf spp ...] with b = v = 1.
    return dict(
        extrinsics=c2w.expand(1, 1, 1, 1, 1, 4, 4),
        intrinsics=k.expand(1, 1, 1, 1, 1, 3, 3),
        coordinates=torch.rand(1, 1, n, 1, 1, 2),
        depths=torch.rand(1, 1, n, 1, 1) + 1.0,
        opacities=torch.rand(1, 1, n, 1, 1),
        raw_gaussians=torch.randn(1, 1, n, 1, 1, 3 + 4 + 3 * 9),
        image_shape=(1, n),
        input_images=torch.rand(1, 1, 3, 1, n),
    ), c2w


def test_adapter_offsets_rotate_into_world():
    adapter = GaussianAdapter(GaussianAdapterCfg(gaussian_scale_min=1e-3, gaussian_scale_max=0.1, sh_degree=2))
    inputs, c2w = _adapter_inputs()
    base = adapter(**inputs).means
    assert torch.equal(adapter(**inputs, offsets=torch.zeros(1, 1, 5, 1, 1, 3)).means, base)
    offsets = torch.randn(1, 1, 5, 1, 1, 3)
    moved = adapter(**inputs, offsets=offsets).means
    torch.testing.assert_close(moved - base, offsets @ c2w[:3, :3].T)


# ---- end to end through the frozen DepthSplat encoder (GPU) ----

ROOT = Path("/mnt/hdd/depthsplat/datasets/re10k_overfit5")


@pytest.fixture(scope="module")
def built_r2f():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    GlobalHydra.instance().clear()
    with initialize(version_base=None, config_path="../../config"):
        cfg_dict = compose(
            config_name="main",
            overrides=[
                "+experiment=re10k", "+approach2=re10k_small", "+approach3=r2f",
                "dataset.view_sampler.num_context_views=2", f"dataset.roots=[{ROOT}]",
                "data_loader.train.batch_size=1", "data_loader.train.num_workers=0",
                "data_loader.train.persistent_workers=false",
            ],
        )
    set_cfg(cfg_dict)
    wrapper, data_module, _, _ = build_wrapper_a2(cfg_dict)
    wrapper.cuda().eval()
    batch = next(iter(data_module.train_dataloader()))
    batch = wrapper.data_shim(wrapper.transfer_batch_to_device(batch, torch.device("cuda"), 0))
    yield wrapper, batch
    GlobalHydra.instance().clear()


@torch.no_grad()
def test_fresh_head_keeps_frozen_means(built_r2f):
    wrapper, batch = built_r2f
    gaussians, _ = wrapper.scores(batch, k=0.5)
    torch.testing.assert_close(gaussians.means, wrapper.frozen_gaussians(batch).means)


@torch.no_grad()
def test_offset_saturates_at_max_offset_times_depth(built_r2f):
    wrapper, batch = built_r2f
    conv = wrapper.score_head.residual_conv
    signs = torch.tensor([1.0, -1.0, 1.0], device=conv.bias.device)
    conv.bias[37:40] = 20.0 * signs  # tanh -> +-1: every Gaussian moves by +-r * depth per camera axis
    try:
        free = wrapper.scores(batch, k=0.5)[0].means
        frozen = wrapper.frozen_gaussians(batch).means
    finally:
        conv.bias[37:40] = 0.0
    r = wrapper.a3_cfg.max_offset
    wrapper.refine_hook.enabled = False  # backbone depth only, head bypassed
    try:
        depth = wrapper.encoder(batch["context"], 0, False)["depths"].flatten(1)  # [b, v*h*w], Gaussian order
    finally:
        wrapper.refine_hook.enabled = True
    c2w = batch["context"]["extrinsics"][..., :3, :3]  # [b, v, 3, 3]
    v = c2w.shape[1]
    diff = (free - frozen).unflatten(1, (v, -1))  # [b, v, h*w, 3] world
    cam = torch.einsum("bvij,bvni->bvnj", c2w, diff)  # R^T diff: camera frame
    expected = r * depth.unflatten(1, (v, -1))[..., None] * signs
    torch.testing.assert_close(cam, expected, rtol=1e-3, atol=1e-5)


def test_old_checkpoint_without_max_offset_counts_as_zero():
    a2 = Approach2Cfg(head_mode="refine", head_arch="transformer", head_norm=True)
    old = {k: v for k, v in asdict(a3_cfg("r2")).items() if k != "max_offset"}
    ckpt = {"a2_head_mode": "refine", "a2_head_norm": True, "a2_head_arch": "transformer", "a3_head_cfg": old}
    check_head_mode(ckpt, a2, a3_cfg("r2"), "x")
    with pytest.raises(ValueError, match="max_offset"):
        check_head_mode(ckpt, a2, a3_cfg("r2f"), "x")
