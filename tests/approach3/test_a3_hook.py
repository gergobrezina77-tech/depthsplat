from dataclasses import asdict

import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from src.approach2.build import check_head_mode
from src.approach2.config import Approach2Cfg
from src.approach2.refine import DepthCapture, RefineHook
from src.approach3.config import load_approach3_cfg


def _x():
    x = torch.randn(2, 42, 16, 16)
    x[:, 3] = torch.rand(2, 16, 16) + 0.5
    return x


def test_hook_passes_and_clears_kwargs():
    calls = []

    class Spy(nn.Module):
        def forward(self, x, **kw):
            calls.append(kw)
            return torch.zeros(x.shape[0], 38, *x.shape[2:])

    regressor, gaussian_head = nn.Identity(), nn.Conv2d(42, 37, 1)
    hook = RefineHook(gaussian_head, Spy(), DepthCapture(regressor))
    hook.head_kwargs = {"k": 0.25, "num_views": 2}
    gaussian_head(regressor(_x()))
    gaussian_head(regressor(_x()))
    assert calls == [{"k": 0.25, "num_views": 2}, {}]


def test_hook_clears_kwargs_when_bypassed():
    regressor, gaussian_head = nn.Identity(), nn.Conv2d(42, 37, 1)
    hook = RefineHook(gaussian_head, nn.Identity(), DepthCapture(regressor))
    hook.enabled = False
    hook.head_kwargs = {"k": 0.25, "num_views": 2}
    gaussian_head(regressor(_x()))
    assert hook.head_kwargs == {}


def test_check_head_mode_mismatches():
    a3 = load_approach3_cfg(OmegaConf.load("config/approach3/r3.yaml"))
    a2 = Approach2Cfg(head_mode="refine", head_arch="transformer", head_norm=True)
    ok = {"a2_head_mode": "refine", "a2_head_norm": True, "a2_head_arch": "transformer", "a3_head_cfg": asdict(a3)}
    check_head_mode(ok, a2, a3, "x")
    with pytest.raises(ValueError, match="head_arch"):
        check_head_mode({**ok, "a2_head_arch": "unet"}, a2, a3, "x")
    with pytest.raises(ValueError, match="head_arch"):  # pre-A3 checkpoint = unet
        check_head_mode({k: v for k, v in ok.items() if k != "a2_head_arch"}, a2, a3, "x")
    with pytest.raises(ValueError, match="cond"):
        check_head_mode({**ok, "a3_head_cfg": {**asdict(a3), "cond": "adaln"}}, a2, a3, "x")


def test_check_head_mode_names_arch_before_norm():
    a2 = Approach2Cfg(head_mode="refine", head_arch="transformer", head_norm=True)
    unet_ckpt = {"a2_head_mode": "refine", "a2_head_norm": False}  # also differs in head_norm
    with pytest.raises(ValueError, match="head_arch"):
        check_head_mode(unet_ckpt, a2, None, "x")
