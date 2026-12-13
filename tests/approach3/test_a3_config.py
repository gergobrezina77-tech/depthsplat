import pytest
from dacite.exceptions import UnexpectedDataError
from omegaconf import OmegaConf

from src.approach2.config import load_approach2_cfg
from src.approach3.config import load_approach3_cfg


def test_defaults_are_r1():
    cfg = load_approach3_cfg(OmegaConf.create({}))
    assert (cfg.dim, cfg.depth, cfg.heads, cfg.patch, cfg.score_after) == (128, 4, 4, 8, 2)
    assert cfg.scope == ["per_view"] * 4 and not cfg.takes_k and cfg.k_blocks() == [False] * 4


def test_k_blocks():
    mk = lambda t: load_approach3_cfg(OmegaConf.create({"approach3": {"cond": "token", "k_target": t}}))
    assert mk("residual").k_blocks() == [False, False, True, True]
    assert mk("all").k_blocks() == [True] * 4


@pytest.mark.parametrize("bad", [
    {"cond": "token", "k_target": "none"},  # k input without k target
    {"cond": "none", "k_target": "all"},  # k target without k input
    {"cond": "film"},
    {"k_target": "score"},
    {"scope": ["per_view"] * 3},  # length != depth
    {"scope": ["per_view", "global", "per_view", "per_view"]},
    {"score_after": 0}, {"score_after": 5},  # must be in [1, depth]
    {"cond": "token", "k_target": "residual", "score_after": 4},  # no block after the split sees k
    {"dim": 130},  # dim % heads != 0 ... and head dim % 8 != 0
])
def test_invalid_raises(bad):
    with pytest.raises(ValueError):
        load_approach3_cfg(OmegaConf.create({"approach3": bad}))


def test_head_arch():
    assert load_approach2_cfg(OmegaConf.create({})).head_arch == "unet"
    with pytest.raises(ValueError):
        load_approach2_cfg(OmegaConf.create({"approach2": {"head_arch": "vit"}}))
    with pytest.raises(ValueError):  # transformer needs refine mode
        load_approach2_cfg(OmegaConf.create({"approach2": {"head_arch": "transformer", "head_mode": "score"}}))


def test_unknown_key_raises():
    with pytest.raises(UnexpectedDataError):
        load_approach3_cfg(OmegaConf.create({"approach3": {"score_afer": 3}}))


def test_transformer_requires_approach3_section():
    a2_only = OmegaConf.create({"approach2": {"head_arch": "transformer", "head_mode": "refine"}})
    with pytest.raises(ValueError, match=r"\+approach3="):
        load_approach3_cfg(a2_only, required=True)
    assert load_approach3_cfg(a2_only).depth == 4  # optional by default
