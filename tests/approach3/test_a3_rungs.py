from pathlib import Path

import pytest
from omegaconf import OmegaConf

from src.approach3.config import load_approach3_cfg

ROOT = Path(__file__).parents[2]

EXPECTED_DIFF = {  # rung -> approach3 keys that differ from the rung before (r1 vs. r0: new head)
    "r2": {"cond", "k_target"}, "r3": {"k_target"}, "r4": {"cond"}, "r5": {"scope"},
}

def rung(name):
    return OmegaConf.load(ROOT / f"config/approach3/{name}.yaml")

def test_each_rung_changes_one_thing():
    for name, keys in EXPECTED_DIFF.items():
        prev = f"r{int(name[1]) - 1}"
        a, b = rung(prev).approach3, rung(name).approach3
        assert set(a) == set(b), f"{prev} and {name} have different approach3 keys"
        assert {k for k in b if a[k] != b[k]} == keys
        assert rung(prev).approach2 == rung(name).approach2

def test_r0_is_unet_r1_is_transformer():
    assert rung("r0").approach2.head_arch == "unet" and "approach3" not in rung("r0")
    assert rung("r1").approach2.head_arch == "transformer"

@pytest.mark.parametrize("name", ["r1", "r2", "r3", "r4", "r5"])
def test_rung_loads(name):
    load_approach3_cfg(rung(name))
