from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import hydra
import pytest
import wandb
from hydra.core.global_hydra import GlobalHydra
from pytorch_lightning.loggers import WandbLogger

from src.approach1.tb_logger import TensorBoardImageLogger
from src.approach2.config import load_approach2_cfg
from src.approach2.loggers import build_loggers, log_image_all

CONFIG_PATH = "../../config"  # relative to this file


@pytest.fixture(autouse=True)
def clean_state():
    GlobalHydra.instance().clear()
    yield
    wandb.finish()
    GlobalHydra.instance().clear()


def _cfg(tmp_path, *overrides):
    with hydra.initialize(version_base=None, config_path=CONFIG_PATH):
        cfg_dict = hydra.compose(
            config_name="main",
            overrides=["+experiment=re10k", "+approach2=re10k_small", f"output_dir={tmp_path}",
                       "wandb.mode=offline", *overrides],
        )
    return cfg_dict, load_approach2_cfg(cfg_dict)


def test_tensorboard_only(tmp_path):
    cfg_dict, a2_cfg = _cfg(tmp_path, "approach2.logger=tensorboard")
    loggers = build_loggers(cfg_dict, a2_cfg, tmp_path)
    assert [type(lg).__name__ for lg in loggers] == ["TensorBoardImageLogger"]
    assert Path(loggers[0].log_dir) == tmp_path / "tensorboard"
    assert not (tmp_path / "wandb").exists()


def test_both_order_name_tags(tmp_path):
    cfg_dict, a2_cfg = _cfg(tmp_path, "approach2.logger=both", "approach2.head_mode=refine")
    tb, wb = build_loggers(cfg_dict, a2_cfg, tmp_path)
    assert isinstance(tb, TensorBoardImageLogger) and isinstance(wb, WandbLogger)
    assert wb._wandb_init["name"] == tmp_path.name
    assert {"a2", "refine", "2v", "re10k"} <= set(wb._wandb_init["tags"])


def test_offline_needs_no_login(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.setenv("NETRC", str(tmp_path / "no_netrc"))
    cfg_dict, a2_cfg = _cfg(tmp_path, "approach2.logger=wandb")
    (wb,) = build_loggers(cfg_dict, a2_cfg, tmp_path)
    assert (tmp_path / "wandb").exists()
    assert wb.experiment.config["approach2"]["logger"] == "wandb"


def test_wandb_id_resumes(tmp_path):
    cfg_dict, a2_cfg = _cfg(tmp_path, "approach2.logger=wandb", "wandb.id=abc123")
    (wb,) = build_loggers(cfg_dict, a2_cfg, tmp_path)
    assert wb._wandb_init["id"] == "abc123" and wb._wandb_init["resume"] == "allow"


def test_log_image_all_fans_out():
    a, b = MagicMock(), MagicMock()
    log_image_all(SimpleNamespace(loggers=[a, b]), "comparison", ["img"], step=7, caption=["s0"])
    for lg in (a, b):
        lg.log_image.assert_called_once_with("comparison", ["img"], step=7, caption=["s0"])


def test_wandb_mode_env_overrides_config(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")
    cfg_dict, a2_cfg = _cfg(tmp_path, "approach2.logger=wandb")  # offline: a regression must not upload
    (wb,) = build_loggers(cfg_dict, a2_cfg, tmp_path)
    assert wb._wandb_init["mode"] == "disabled"
    assert not (tmp_path / "wandb").exists()
