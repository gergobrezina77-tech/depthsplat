import hydra
import pytest
from dacite.exceptions import UnexpectedDataError
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from src.approach2.config import load_approach2_cfg

CONFIG_PATH = "../../config"  # relative to this file


@pytest.fixture(autouse=True)
def clear_hydra():
    GlobalHydra.instance().clear()
    yield
    GlobalHydra.instance().clear()


def test_load_approach2_cfg_defaults():
    cfg = load_approach2_cfg(OmegaConf.create({}))
    assert cfg.k_min == 0.01 and cfg.temperature == 1.0 and cfg.head_ckpt is None


def test_yaml_composes():
    with hydra.initialize(version_base=None, config_path=CONFIG_PATH):
        cfg_dict = hydra.compose(
            config_name="main",
            overrides=["+experiment=re10k", "+approach2=re10k_small"],
        )
    assert cfg_dict.model.encoder.supervise_intermediate_depth is False
    assert cfg_dict.model.encoder.return_depth is True
    assert load_approach2_cfg(cfg_dict).eval_budgets == [0.05, 0.1, 0.25, 0.5, 1.0]
    assert load_approach2_cfg(cfg_dict).logger == "both" and cfg_dict.wandb.mode == "online"
    assert (cfg_dict.wandb.entity, cfg_dict.wandb.project) == ("FelixGreg", "depthsplat")


def test_dl3dv_yaml_logs_to_wandb():
    with hydra.initialize(version_base=None, config_path=CONFIG_PATH):
        cfg_dict = hydra.compose(config_name="main", overrides=["+experiment=dl3dv", "+approach2=dl3dv_small"])
    assert load_approach2_cfg(cfg_dict).logger == "both" and cfg_dict.wandb.mode == "online"
    assert (cfg_dict.wandb.entity, cfg_dict.wandb.project) == ("FelixGreg", "depthsplat")


def test_new_keys_defaults():
    cfg = load_approach2_cfg(OmegaConf.create({}))
    assert cfg.head_mode == "score" and cfg.precision == "32"


def test_precision_int_coerced():
    assert load_approach2_cfg(OmegaConf.create({"approach2": {"precision": 32}})).precision == "32"


def test_logger_default():
    assert load_approach2_cfg(OmegaConf.create({})).logger == "tensorboard"


@pytest.mark.parametrize("key,value", [("head_mode", "merge"), ("precision", "16"), ("logger", "mlflow")])
def test_rejects_unknown_values(key, value):
    with pytest.raises(ValueError):
        load_approach2_cfg(OmegaConf.create({"approach2": {key: value}}))


def test_unknown_key_raises():
    with pytest.raises(UnexpectedDataError):
        load_approach2_cfg(OmegaConf.create({"approach2": {"head_ach": "transformer"}}))


def test_accumulate_grad_batches():
    assert load_approach2_cfg(OmegaConf.create({})).accumulate_grad_batches == 1
    cfg = load_approach2_cfg(OmegaConf.create({"approach2": {"accumulate_grad_batches": 6}}))
    assert cfg.accumulate_grad_batches == 6


def test_stability_defaults_keep_old_behavior():
    cfg = load_approach2_cfg(OmegaConf.create({}))
    assert cfg.head_norm is False and cfg.adam_eps == 1e-8


@pytest.mark.parametrize("experiment,approach2", [("re10k", "re10k_small"), ("dl3dv", "dl3dv_small")])
def test_a2_configs_enable_stability_fixes(experiment, approach2):
    with hydra.initialize(version_base=None, config_path=CONFIG_PATH):
        cfg_dict = hydra.compose(
            config_name="main",
            overrides=[f"+experiment={experiment}", f"+approach2={approach2}"],
        )
    cfg = load_approach2_cfg(cfg_dict)
    assert cfg.head_norm is True and cfg.adam_eps == 1e-6
