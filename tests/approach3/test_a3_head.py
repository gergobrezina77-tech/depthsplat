import pytest
import torch
from omegaconf import OmegaConf

from src.approach3.config import load_approach3_cfg
from src.approach3.head import TransformerHead

RUNGS = {  # approach3 sections of R1-R5 (Task 4 turns these into config files)
    "r1": {},
    "r2": {"cond": "token", "k_target": "residual"},
    "r3": {"cond": "token", "k_target": "all"},
    "r4": {"cond": "adaln", "k_target": "all"},
    "r5": {"cond": "adaln", "k_target": "all", "scope": ["per_view", "all_view"] * 2},
}
SMALL = {"dim": 32, "heads": 4}  # CPU-sized; head dim 8

def make(rung, **kw):
    return TransformerHead(load_approach3_cfg(OmegaConf.create({"approach3": {**RUNGS[rung], **SMALL, **kw}})))

def x_in(bv=4, h=32, w=48):
    return torch.randn(bv, 38, h, w)

def randomize(head):  # leave init: zero-init parts would hide k effects
    with torch.no_grad():
        for p in head.parameters():
            p.add_(torch.randn_like(p) * 0.05)

@pytest.mark.parametrize("rung", RUNGS)
def test_shape_and_zero_residual_at_init(rung):
    out = make(rung)(x_in(), k=0.3, num_views=2)
    assert out.shape == (4, 38, 32, 48)
    assert torch.equal(out[:, :37], torch.zeros_like(out[:, :37]))

def test_r2_score_ignores_k_residual_uses_it():
    head = make("r2"); randomize(head); x = x_in()
    a, b = head(x, k=0.05, num_views=2), head(x, k=0.9, num_views=2)
    torch.testing.assert_close(a[:, 37], b[:, 37])
    assert not torch.allclose(a[:, :37], b[:, :37])

@pytest.mark.parametrize("rung", ["r3", "r4", "r5"])
def test_score_depends_on_k(rung):
    head = make(rung); randomize(head); x = x_in()
    assert not torch.allclose(head(x, k=0.05, num_views=2)[:, 37], head(x, k=0.9, num_views=2)[:, 37])

def test_r1_ignores_k():
    head = make("r1"); randomize(head); x = x_in()
    torch.testing.assert_close(head(x, num_views=2), head(x, k=0.5, num_views=2))

@pytest.mark.parametrize("rung", ["r2", "r3", "r4", "r5"])
def test_k_required(rung):
    with pytest.raises(ValueError):
        make(rung)(x_in(), num_views=2)

@pytest.mark.parametrize("rung,mixes", [("r4", False), ("r5", True)])
def test_view_mixing(rung, mixes):
    head = make(rung); randomize(head); x = x_in()
    x2 = x.clone(); x2[1] += 1.0                      # change view 1 of batch element 0
    same = torch.allclose(head(x, k=0.5, num_views=2)[0], head(x2, k=0.5, num_views=2)[0])
    assert same != mixes

@pytest.mark.parametrize("kw,call", [
    ({}, {"num_views": 3}),                               # BV=4 not divisible by 3
    ({"max_views": 2}, {"num_views": 4}),                 # all-view rung above max_views
])
def test_bad_views_raise(kw, call):
    with pytest.raises(ValueError):
        make("r5", **kw)(x_in(), k=0.5, **call)

def test_bad_resolution_raises():
    with pytest.raises(ValueError):
        make("r1")(x_in(h=30))

def test_default_size_close_to_unet():
    n = lambda r: sum(p.numel() for p in TransformerHead(load_approach3_cfg(OmegaConf.create({"approach3": RUNGS[r]}))).parameters())
    assert 1.3e6 < n("r1") < 1.7e6 and n("r4") < 2.1e6
