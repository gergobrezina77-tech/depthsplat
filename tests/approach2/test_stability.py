from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import pytest
import torch
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra

from src.approach2.build import build_wrapper_a2, check_head_mode
from src.approach2.config import Approach2Cfg
from src.global_cfg import set_cfg

CONFIG_PATH = "../../config"  # relative to this file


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


def _attach(w, scale: float | None):
    # Minimal trainer stand-in: what configure_optimizers and on_before_optimizer_step read.
    scaler = None if scale is None else SimpleNamespace(get_scale=lambda: scale)
    w._trainer = SimpleNamespace(
        max_steps=10, global_step=123, precision_plugin=SimpleNamespace(scaler=scaler)
    )
    for p in w.parameters():
        if p.requires_grad:
            p.grad = torch.zeros_like(p)


def test_head_has_groupnorm(wrapper):
    assert any(isinstance(m, torch.nn.GroupNorm) for m in wrapper.score_head.enc.modules())


def test_optimizer_uses_configured_eps(wrapper):
    _attach(wrapper, None)
    try:
        optimizer = wrapper.configure_optimizers()["optimizer"]
    finally:
        wrapper._trainer = None
    assert all(group["eps"] == 1e-6 for group in optimizer.param_groups)


def test_resume_overrides_saved_eps(wrapper):
    checkpoint = {"optimizer_states": [{"state": {}, "param_groups": [{"eps": 1e-8}, {"eps": 1e-8}]}]}
    wrapper.on_load_checkpoint(checkpoint)
    assert [g["eps"] for g in checkpoint["optimizer_states"][0]["param_groups"]] == [1e-6, 1e-6]


@pytest.mark.parametrize("scale", [None, 1.0, 2048.0])
def test_healthy_step_passes(wrapper, scale):
    _attach(wrapper, scale)
    try:
        wrapper.on_before_optimizer_step(None)
    finally:
        wrapper._trainer = None


def test_collapsed_loss_scale_stops_training(wrapper):
    _attach(wrapper, 0.5)
    try:
        with pytest.raises(RuntimeError, match="loss scale"):
            wrapper.on_before_optimizer_step(None)
    finally:
        wrapper._trainer = None


def test_non_finite_weights_stop_training(wrapper):
    _attach(wrapper, None)
    p = next(p for p in wrapper.parameters() if p.requires_grad)
    saved = p.detach().clone()
    try:
        with torch.no_grad():
            p.view(-1)[0] = float("nan")
        with pytest.raises(RuntimeError, match="non-finite"):
            wrapper.on_before_optimizer_step(None)
    finally:
        with torch.no_grad():
            p.copy_(saved)
        wrapper._trainer = None


def test_checkpoint_records_head_norm(wrapper):
    checkpoint = {"state_dict": {}}
    wrapper.on_save_checkpoint(checkpoint)
    assert checkpoint["a2_head_norm"] is True


@pytest.mark.parametrize("saved,requested,ok", [
    (None, False, True), (None, True, False), (True, True, True), (True, False, False),
])
def test_head_norm_mismatch_raises(saved, requested, ok):
    ckpt = {"a2_head_mode": "refine"} | ({} if saved is None else {"a2_head_norm": saved})
    if ok:
        check_head_mode(ckpt, Approach2Cfg(head_mode="refine", head_norm=requested), None, "x.ckpt")
    else:
        with pytest.raises(ValueError, match="head_norm"):
            check_head_mode(ckpt, Approach2Cfg(head_mode="refine", head_norm=requested), None, "x.ckpt")


@pytest.mark.parametrize("saved,requested,ok", [
    (None, False, True), (None, True, False), (True, True, True), (True, False, False),
])
def test_down_norm_mismatch_raises(saved, requested, ok):
    ckpt = {"a2_head_mode": "refine"} | ({} if saved is None else {"a2_down_norm": saved})
    if ok:
        check_head_mode(ckpt, Approach2Cfg(head_mode="refine", down_norm=requested), None, "x.ckpt")
    else:
        with pytest.raises(ValueError, match="down_norm"):
            check_head_mode(ckpt, Approach2Cfg(head_mode="refine", down_norm=requested), None, "x.ckpt")


class _MetricsStub:
    def __init__(self):
        self.rows = []

    def log_metrics(self, metrics, step=None):
        self.rows.append((step, metrics))


def test_train_loss_is_the_mean_of_each_10_step_window(wrapper):
    stub = _MetricsStub()
    wrapper.a2_loss_window, wrapper.a2_loss_sum, wrapper.a2_loss_count = 0, 0.0, 0
    # Two batches per optimizer step (accumulation), steps 0..21.
    feed = [(step, float(step)) for step in range(22) for _ in range(2)]
    try:
        with patch.object(type(wrapper), "loggers", new_callable=PropertyMock, return_value=[stub]):
            for step, loss in feed:
                wrapper._trainer = SimpleNamespace(global_step=step)
                wrapper._log_train_loss(torch.tensor(loss))
    finally:
        wrapper._trainer = None
    assert [(step, round(float(m["loss/train"]), 6)) for step, m in stub.rows] == [(9, 4.5), (19, 14.5)]
