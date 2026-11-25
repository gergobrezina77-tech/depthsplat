import pytest
import torch
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra

import src.approach2.training as training
import src.approach2.validation as validation
from src.approach2.build import build_wrapper_a2
from src.global_cfg import set_cfg

CONFIG_PATH = "../../config"  # relative to this file


def _oom(*args, **kwargs):
    raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.09 GiB.")


class _OomBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.sum()

    @staticmethod
    def backward(ctx, grad):
        _oom()


@pytest.fixture(scope="module")
def wrapper():
    GlobalHydra.instance().clear()
    with initialize(version_base=None, config_path=CONFIG_PATH):
        cfg_dict = compose(
            config_name="main",
            overrides=["+experiment=re10k", "+approach2=re10k_small", "approach2.head_mode=refine"],
        )
    set_cfg(cfg_dict)
    w, _, _, _ = build_wrapper_a2(cfg_dict)
    w.log = lambda *a, **kw: None
    yield w
    GlobalHydra.instance().clear()


def _head_params(w):
    return [p for p in w.parameters() if p.requires_grad]


def test_forward_oom_gives_zero_gradient(wrapper, monkeypatch):
    monkeypatch.setattr(training, "masked_training_step", _oom)
    before = wrapper.a2_oom_skips["forward"]
    wrapper.zero_grad()
    loss = wrapper.training_step({"scene": ["s0"]}, 0)
    assert loss.requires_grad and loss.item() == 0.0
    wrapper.backward(loss)
    assert all(p.grad is not None and p.grad.abs().max() == 0 for p in _head_params(wrapper))
    assert wrapper.a2_oom_skips["forward"] == before + 1


def test_backward_oom_restores_accumulated_gradients(wrapper):
    params = _head_params(wrapper)
    for i, p in enumerate(params):
        p.grad = torch.full_like(p, float(i + 1))
    saved = [p.grad.clone() for p in params]
    before = wrapper.a2_oom_skips["backward"]
    loss = _OomBackward.apply(params[0])
    wrapper.backward(loss)
    assert all(torch.equal(p.grad, g) for p, g in zip(params, saved))
    assert wrapper.a2_oom_skips["backward"] == before + 1


def test_validation_oom_skips_batch(wrapper, monkeypatch):
    monkeypatch.setattr(validation, "budget_validation_step", _oom)
    before = wrapper.a2_oom_skips["val"]
    assert wrapper.validation_step({"scene": ["s0"]}, 0) is None
    assert wrapper.a2_oom_skips["val"] == before + 1
