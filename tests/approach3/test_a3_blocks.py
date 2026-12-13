import pytest
import torch

from src.approach3.blocks import Block, attention
from src.approach3.budget import BudgetEmbedding


def test_budget_embedding_distinct_and_finite():
    emb = BudgetEmbedding(32)
    out = emb(torch.tensor([0.01, 0.05, 0.1, 0.25, 1.0]))
    assert out.shape == (5, 32) and torch.isfinite(out).all()
    assert torch.cdist(out, out).masked_fill(torch.eye(5, dtype=bool), 1).min() > 1e-4


def test_adaln_block_is_identity_at_init():
    blk = Block(32, 4, 4, adaln=True)
    x, c = torch.randn(3, 10, 32), torch.randn(3, 32)
    torch.testing.assert_close(blk(x, c), x)


def test_adaln_block_needs_c():
    with pytest.raises(ValueError):
        Block(32, 4, 4, adaln=True)(torch.randn(1, 4, 32), None)


def test_plain_block_changes_x_and_is_per_sequence():
    blk = Block(32, 4, 4, adaln=False)
    x = torch.randn(2, 10, 32)
    y = blk(x, None)
    assert not torch.allclose(y, x)
    x2 = x.clone()
    x2[1] += 1.0  # sequences never mix
    torch.testing.assert_close(blk(x2, None)[0], y[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_uses_efficient_kernel_only():
    # fp16 at the R1 10-view token count runs; a shape the efficient kernel rejects (head dim 260,
    # not a multiple of 8) raises instead of falling back to the math kernel.
    q = torch.randn(10, 4, 1793, 32, device="cuda", dtype=torch.float16)
    assert attention(q, q, q).shape == q.shape
    bad = torch.randn(1, 1, 16, 260, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError):
        attention(bad, bad, bad)
