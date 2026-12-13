from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize
from hydra.core.global_hydra import GlobalHydra

from src.approach1.budget import budget_count
from src.approach2.build import build_wrapper_a2, check_head_mode
from src.approach2.evaluation import budget_test_step
from src.approach2.training import masked_training_step
from src.approach2.validation import VAL_LOSS_KS, budget_validation_step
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
    with pytest.raises(ValueError, match="k-aware head"):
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


def test_head_gets_num_views(built):
    wrapper, batch, _ = built
    head = wrapper.refine_hook.head
    seen = []
    orig = head.forward
    head.forward = lambda x, **kw: seen.append(kw) or orig(x, **kw)
    try:
        with torch.no_grad():
            wrapper.scores(batch, k=0.5)
    finally:
        del head.forward  # drop the instance attribute, back to the class method
    assert len(seen) == 1 and seen[0]["num_views"] == 2 and seen[0]["k"] == 0.5


def _spy_scores(wrapper, monkeypatch):
    calls = []  # (k, timings)
    orig = wrapper.scores

    def spy(b, timings=None, k=None):
        calls.append((k, timings))
        return orig(b, timings, k)

    monkeypatch.setattr(wrapper, "scores", spy)
    return calls


def test_training_step_feeds_sampled_k(built, monkeypatch):
    wrapper, batch, _ = built
    calls = _spy_scores(wrapper, monkeypatch)
    monkeypatch.setattr(wrapper, "log", lambda *a, **kw: None)
    masked_training_step(wrapper, batch)
    cfg = wrapper.a2_cfg
    assert len(calls) == 1 and cfg.k_min <= calls[0][0] <= cfg.k_max


def test_unet_training_step_passes_no_k(built_r0, monkeypatch):
    wrapper, batch = built_r0
    calls = _spy_scores(wrapper, monkeypatch)
    monkeypatch.setattr(wrapper, "log", lambda *a, **kw: None)
    masked_training_step(wrapper, batch)
    assert [k for k, _ in calls] == [None]


def test_validation_one_pass_per_budget(built, monkeypatch):
    wrapper, batch, _ = built
    calls = _spy_scores(wrapper, monkeypatch)
    logged = {}
    monkeypatch.setattr(wrapper, "log", lambda name, value, *a, **kw: logged.__setitem__(name, value))
    wrapper.on_validation_epoch_start()
    wrapper.a2_val_image_done = True  # skip image logging
    with torch.no_grad():
        budget_validation_step(wrapper, batch)
    cfg = wrapper.a2_cfg
    val_loss_ks = [cfg.k_min + (cfg.k_max - cfg.k_min) * (j + 0.5) / VAL_LOSS_KS for j in range(VAL_LOSS_KS)]
    assert [k for k, _ in calls] == [*cfg.eval_budgets, *val_loss_ks]
    for k in cfg.eval_budgets:
        assert f"val/psnr@{k}" in logged and f"val/psnr_minus_random@{k}" in logged
    assert "loss/val" in logged and "val/psnr_full_minus_frozen" in logged


def test_eval_rows_per_budget(built, monkeypatch):
    wrapper, batch, _ = built
    calls = _spy_scores(wrapper, monkeypatch)
    cfg = wrapper.a2_cfg
    methods = ["refine", "refine_random", "refine_opacity", "random", "opacity"]
    monkeypatch.setattr(cfg, "eval_methods", methods)
    monkeypatch.setattr(wrapper, "a2_warm", False)
    wrapper.a2_rows.clear()
    budget_test_step(wrapper, batch)
    # Warm-up (untimed) with the first budget, then one timed pass per budget.
    assert [k for k, _ in calls] == [cfg.eval_budgets[0], *cfg.eval_budgets]
    assert calls[0][1] is None
    timed = dict(calls[1:])
    assert set(wrapper.a2_rows) == {(m, k) for m in methods for k in cfg.eval_budgets}
    for (method, k), rows in wrapper.a2_rows.items():
        assert rows[0]["kept"] == budget_count(rows[0]["n_total"], k)
        if method.startswith("refine"):
            assert rows[0]["head_time"] == timed[k]["head_time"]
            assert rows[0]["encode_time"] == timed[k]["encode_time"]
    wrapper.a2_rows.clear()
