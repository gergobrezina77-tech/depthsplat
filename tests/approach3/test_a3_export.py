import torch

from src.approach2.export_3d import BUDGETS, refine_sets
from src.model.types import Gaussians

G = 40


def _gaussians(fill: float) -> Gaussians:
    return Gaussians(
        means=torch.full((1, G, 3), fill),
        covariances=torch.eye(3).expand(1, G, 3, 3).clone(),
        harmonics=torch.zeros(1, G, 3, 1),
        opacities=torch.full((1, G), fill),
    )


class FakeWrapper:
    def __init__(self, takes_k: bool):
        self.head_takes_k = takes_k
        self.calls = []

    def frozen_gaussians(self, batch):
        return _gaussians(-1.0)

    def scores(self, batch, timings=None, k=None):
        if self.head_takes_k and k is None:
            raise ValueError("k-aware head needs k")
        self.calls.append(k)
        return _gaussians(0.0 if k is None else k), torch.arange(G, dtype=torch.float32)[None]


def test_k_aware_head_gets_one_pass_per_budget():
    wrapper = FakeWrapper(takes_k=True)
    sets = refine_sets(wrapper, {})
    assert wrapper.calls == BUDGETS
    assert list(sets) == ["frozen"] + [f"refine_k{k}" for k in BUDGETS]
    for k in BUDGETS:
        # Each set comes from the pass at its own budget.
        assert torch.all(sets[f"refine_k{k}"].opacities == k)


def test_blind_head_gets_one_pass():
    wrapper = FakeWrapper(takes_k=False)
    sets = refine_sets(wrapper, {})
    assert wrapper.calls == [None]
    assert list(sets) == ["frozen"] + [f"refine_k{k}" for k in BUDGETS]
    assert [sets[f"refine_k{k}"].means.shape[1] for k in BUDGETS] == [G, G // 4, G // 10]
