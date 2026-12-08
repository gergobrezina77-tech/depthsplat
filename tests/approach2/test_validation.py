import random
from unittest.mock import PropertyMock, patch

import pytest
import torch

from src.approach2.validation import budget_validation_step, log_pending_val_image
from tests.approach2.test_wrapper import built  # noqa: F401

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _LoggerStub:
    def __init__(self):
        self.images = []

    def log_image(self, key, images, step=None, caption=None):
        self.images.append((key, images, caption))


def test_budget_validation_step(built):  # noqa: F811
    wrapper, batch = built
    logged = {}
    wrapper.log = lambda name, value, *a, **kw: logged.__setitem__(name, value)
    stub = _LoggerStub()
    saved = wrapper.a2_cfg.val_image_scene
    wrapper.a2_cfg.val_image_scene = None
    wrapper.on_validation_epoch_start()
    try:
        with patch.object(type(wrapper), "loggers", new_callable=PropertyMock, return_value=[stub]):
            # Unshimmed batch is not available here; the step shims itself and shim is idempotent.
            budget_validation_step(wrapper, batch)
            budget_validation_step(wrapper, batch)
    finally:
        wrapper.a2_cfg.val_image_scene = saved
    for k in wrapper.a2_cfg.eval_budgets:
        assert f"val/psnr@{k}" in logged and f"val/psnr_minus_random@{k}" in logged
    assert len(stub.images) == 1
    assert wrapper.a2_val_image_done
    assert "loss/val" in logged and torch.isfinite(torch.as_tensor(logged["loss/val"]))


def test_comparison_image_columns_and_scene(built):  # noqa: F811
    wrapper, batch = built
    wrapper.log = lambda *a, **kw: None
    stub = _LoggerStub()
    saved = wrapper.a2_cfg.val_image_scene
    try:
        with patch.object(type(wrapper), "loggers", new_callable=PropertyMock, return_value=[stub]):
            wrapper.a2_cfg.val_image_scene = "some-other-scene"
            wrapper.on_validation_epoch_start()
            budget_validation_step(wrapper, batch)
            assert stub.images == [] and not wrapper.a2_val_image_done
            wrapper.a2_cfg.val_image_scene = batch["scene"][0]
            budget_validation_step(wrapper, batch)
    finally:
        wrapper.a2_cfg.val_image_scene = saved
    assert len(stub.images) == 1
    _, images, caption = stub.images[0]
    # GT | frozen | one column per budget, 8 px gaps and an 8 px border.
    w = batch["target"]["image"].shape[-1]
    n = 2 + len(wrapper.a2_cfg.eval_budgets)
    assert images[0].shape[1] == n * w + (n - 1) * 8 + 16
    assert caption == batch["scene"]


def test_comparison_image_random_scene_and_view(built):  # noqa: F811
    wrapper, batch = built
    wrapper.log = lambda *a, **kw: None
    stub = _LoggerStub()
    saved = wrapper.a2_cfg.val_image_scene, wrapper.a2_last_image_step
    wrapper.a2_cfg.val_image_scene, wrapper.a2_last_image_step = "random", None
    picks = set()
    try:
        with patch.object(type(wrapper), "loggers", new_callable=PropertyMock, return_value=[stub]):
            for seed in range(8):
                wrapper.on_validation_epoch_start()
                wrapper.a2_val_image_rng = random.Random(seed)
                for _ in range(3):
                    budget_validation_step(wrapper, batch)

                # Reservoir: nothing is logged before the validation ends, then exactly one image.
                assert len(stub.images) == seed
                log_pending_val_image(wrapper)
                assert len(stub.images) == seed + 1
                picks.add(wrapper.a2_val_image_pick)
                wrapper.a2_last_image_step = None
    finally:
        wrapper.a2_cfg.val_image_scene, wrapper.a2_last_image_step = saved
    _, images, caption = stub.images[-1]
    assert caption[0].startswith(batch["scene"][0])
    w = batch["target"]["image"].shape[-1]
    n = 2 + len(wrapper.a2_cfg.eval_budgets)
    assert images[0].shape[1] == n * w + (n - 1) * 8 + 16

    # 3 identical batches x target views: the seeds must not all pick the same candidate.
    assert len(picks) > 1


def test_comparison_image_only_every_n_steps(built):  # noqa: F811
    wrapper, batch = built
    wrapper.log = lambda *a, **kw: None
    stub = _LoggerStub()
    saved = wrapper.a2_cfg.val_image_every, wrapper.a2_cfg.val_image_scene
    wrapper.a2_cfg.val_image_every, wrapper.a2_cfg.val_image_scene = 1000, None
    try:
        with patch.object(type(wrapper), "loggers", new_callable=PropertyMock, return_value=[stub]):
            # global_step is 0 without a trainer: an image at step 0 was already logged, so skip.
            wrapper.a2_last_image_step = 0
            wrapper.on_validation_epoch_start()
            budget_validation_step(wrapper, batch)
            assert stub.images == []
            wrapper.a2_last_image_step = None
            wrapper.on_validation_epoch_start()
            budget_validation_step(wrapper, batch)
    finally:
        wrapper.a2_cfg.val_image_every, wrapper.a2_cfg.val_image_scene = saved
    assert len(stub.images) == 1 and wrapper.a2_last_image_step == 0
