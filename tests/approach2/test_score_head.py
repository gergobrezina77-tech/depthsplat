from pathlib import Path

import pytest
import torch

from src.approach2.score_head import ScoreHead


def test_score_head_shape():
    assert ScoreHead()(torch.randn(2, 38, 256, 256)).shape == (2, 1, 256, 256)


def test_score_head_param_budget():
    n = sum(p.numel() for p in ScoreHead().parameters())
    assert 200_000 < n < 1_500_000


def test_score_head_rejects_bad_resolution():
    with pytest.raises(ValueError):
        ScoreHead()(torch.randn(1, 38, 100, 100))


def test_refine_output_and_zero_init():
    head = ScoreHead(out_channels=38, zero_init_channels=37)
    out = head(torch.randn(2, 38, 64, 64))
    assert out.shape == (2, 38, 64, 64)
    assert torch.equal(out[:, :37], torch.zeros_like(out[:, :37]))
    assert out[:, 37].abs().sum() > 0


def test_v1_checkpoint_loads_strict():
    path = Path("outputs/approach2/overfit5_fix1/checkpoints/epoch_1499-step_3000.ckpt")
    if not path.exists():
        pytest.skip(f"{path} not found")
    state = torch.load(path, map_location="cpu")["state_dict"]
    prefix = "score_head."
    state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    ScoreHead().load_state_dict(state, strict=True)


def test_norm_adds_groupnorm_after_every_conv_of_the_double_convs():
    head = ScoreHead(out_channels=38, zero_init_channels=37, norm=True)
    n_norms = sum(isinstance(m, torch.nn.GroupNorm) for m in head.modules())
    assert n_norms == 1 + 2 * (len(head.enc) + len(head.dec))
    out = head(torch.randn(2, 38, 64, 64))
    assert torch.equal(out[:, :37], torch.zeros_like(out[:, :37]))


def _worst_direction_growth(head: ScoreHead, x: torch.Tensor, steps: int) -> float:
    # Max-size Adam steps (~3 lr) on every weight, all pushing |output| up: the coordinated spike update.
    with torch.no_grad():
        base = head(x).abs().mean()
    for _ in range(steps):
        head.zero_grad()
        head(x).abs().mean().backward()
        with torch.no_grad():
            for p in head.parameters():
                p.add_(1e-3 * p.grad.sign())
    with torch.no_grad():
        return (head(x).abs().mean() / base).item()


@pytest.mark.parametrize("norm", [False, True])
def test_norm_stops_amplification_through_the_layers(norm):
    torch.manual_seed(0)
    x = torch.randn(1, 38, 32, 32)
    growth = _worst_direction_growth(ScoreHead(norm=norm), x, steps=10)
    if norm:
        assert growth < 20.0
    else:
        assert growth > 1e4
