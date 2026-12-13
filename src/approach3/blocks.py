import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel


def attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    # q, k, v: [n, heads, L, head_dim]. On CUDA only the efficient kernel is allowed (raises
    # instead of falling back to the math kernel, which would materialize the full attention matrix).
    if q.is_cuda:
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v)
    return F.scaled_dot_product_attention(q, k, v)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int, adaln: bool) -> None:
        super().__init__()
        self.heads = heads
        self.adaln = adaln
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=not adaln)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=not adaln)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim),
            nn.GELU(),
            nn.Linear(mlp_ratio * dim, dim),
        )
        if adaln:
            # adaLN-zero: modulation starts at zero, so the block is the identity at init.
            self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
            nn.init.zeros_(self.modulation[1].weight)
            nn.init.zeros_(self.modulation[1].bias)

    def attn(self, x: Tensor) -> Tensor:
        n, length, dim = x.shape
        q, k, v = self.qkv(x).view(n, length, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        out = attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(n, length, dim))

    def forward(self, x: Tensor, c: Tensor | None) -> Tensor:
        # x: [n, L, dim]; c: [n, dim], required iff adaln.
        if not self.adaln:
            x = x + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))

        if c is None:
            raise ValueError("adaLN block needs a conditioning vector c")
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(c)[:, None].chunk(6, dim=-1)
        x = x + gate1 * self.attn(self.norm1(x) * (1 + scale1) + shift1)
        return x + gate2 * self.mlp(self.norm2(x) * (1 + scale2) + shift2)
