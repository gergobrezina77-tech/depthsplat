from unittest.mock import PropertyMock, patch

import pytest
import torch

from src.approach2.validation import budget_validation_step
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
    wrapper.on_validation_epoch_start()
    with patch.object(type(wrapper), "loggers", new_callable=PropertyMock, return_value=[stub]):
        # Unshimmed batch is not available here; the step shims itself and shim is idempotent.
        budget_validation_step(wrapper, batch)
        budget_validation_step(wrapper, batch)
    for k in wrapper.a2_cfg.eval_budgets:
        assert f"val/psnr@{k}" in logged and f"val/psnr_minus_random@{k}" in logged
    assert len(stub.images) == 1
    assert wrapper.a2_val_image_done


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
