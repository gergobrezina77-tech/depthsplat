import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .blocks import Block
from .budget import BudgetEmbedding
from .config import TransformerHeadCfg

SCORE_CHANNELS = 16  # width of the score branch before its final conv


def sincos_2d(dim: int, rows: int, cols: int, device: torch.device) -> Tensor:
    # Fixed 2D position [rows * cols, dim]: half the channels encode the row, half the column.
    def axis(n: int, d: int) -> Tensor:
        freqs = 10000.0 ** (-torch.arange(d // 2, device=device) / (d // 2))
        angles = torch.arange(n, device=device)[:, None] * freqs
        return torch.cat([angles.sin(), angles.cos()], dim=-1)

    row_emb = axis(rows, dim // 2)[:, None].expand(rows, cols, dim // 2)
    col_emb = axis(cols, dim // 2)[None].expand(rows, cols, dim // 2)
    return torch.cat([row_emb, col_emb], dim=-1).reshape(rows * cols, dim)


class TransformerHead(nn.Module):
    def __init__(self, cfg: TransformerHeadCfg, in_channels: int = 38) -> None:
        super().__init__()
        self.cfg = cfg
        self.k_blocks = cfg.k_blocks()
        self.all_view = [s == "all_view" for s in cfg.scope]
        stem = cfg.stem_channels
        p = cfg.patch

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem, 3, padding=1),
            nn.GroupNorm(8, stem),
            nn.GELU(),
        )
        self.patchify = nn.Conv2d(stem, cfg.dim, p, stride=p)
        if any(self.all_view):
            self.view_embed = nn.Embedding(cfg.max_views, cfg.dim)
            nn.init.normal_(self.view_embed.weight, std=0.02)
        if cfg.takes_k:
            self.budget = BudgetEmbedding(cfg.dim, cfg.n_freqs)
        self.blocks = nn.ModuleList(
            Block(cfg.dim, cfg.heads, cfg.mlp_ratio, adaln=cfg.cond == "adaln" and use_k)
            for use_k in self.k_blocks
        )

        # Score readout after block `score_after`, residual readout after the last block.
        self.score_proj = nn.Linear(cfg.dim, p * p * SCORE_CHANNELS)
        self.score_conv = nn.Conv2d(SCORE_CHANNELS + stem, 1, 3, padding=1)
        self.residual_proj = nn.Linear(cfg.dim, p * p * stem)
        # Residual: 37 raw-channel corrections, then 3 free-means offset channels if max_offset > 0.
        offset_channels = 3 if cfg.max_offset > 0 else 0
        self.residual_conv = nn.Conv2d(2 * stem, in_channels - 1 + offset_channels, 3, padding=1)
        nn.init.zeros_(self.residual_conv.weight)
        nn.init.zeros_(self.residual_conv.bias)

    def readout(self, tokens: Tensor, proj: nn.Linear, conv: nn.Conv2d, skip: Tensor, grid: tuple[int, int]) -> Tensor:
        # tokens: [n, L, dim] patch tokens -> [n, out, H, W] via pixel shuffle and the full-res skip.
        n = tokens.shape[0]
        feat = proj(tokens).transpose(1, 2).reshape(n, -1, *grid)
        feat = F.pixel_shuffle(feat, self.cfg.patch)
        return conv(torch.cat([feat, skip], dim=1))

    def forward(self, x: Tensor, k: float | None = None, num_views: int = 1) -> Tensor:
        cfg = self.cfg
        bv, _, h, w = x.shape
        if h % cfg.patch != 0 or w % cfg.patch != 0:
            raise ValueError(f"image size {h}x{w} must be divisible by patch {cfg.patch}")
        if cfg.takes_k and k is None:
            raise ValueError("this head needs k (approach3.k_target is not none)")
        if bv % num_views != 0:
            raise ValueError(f"batch {bv} is not divisible by num_views {num_views}")
        if any(self.all_view) and num_views > cfg.max_views:
            raise ValueError(f"num_views {num_views} exceeds approach3.max_views {cfg.max_views}")

        skip = self.stem(x)
        grid = (h // cfg.patch, w // cfg.patch)
        tokens = self.patchify(skip).flatten(2).transpose(1, 2)
        tokens = tokens + sincos_2d(cfg.dim, *grid, x.device)
        if any(self.all_view):
            view_idx = torch.arange(bv, device=x.device) % num_views
            tokens = tokens + self.view_embed(view_idx)[:, None]

        # k is embedded once per forward; ignored on heads without k.
        c = self.budget(torch.full((bv,), k, device=x.device, dtype=x.dtype)) if cfg.takes_k else None

        has_token = False
        score = None
        for i, block in enumerate(self.blocks):
            if cfg.cond == "token" and self.k_blocks[i] and not has_token:
                tokens = torch.cat([c[:, None], tokens], dim=1)
                has_token = True
            block_c = c if cfg.cond == "adaln" and self.k_blocks[i] else None
            if self.all_view[i]:
                n, length, dim = tokens.shape
                mixed = tokens.reshape(bv // num_views, num_views * length, dim)
                block_c = None if block_c is None else block_c[::num_views]
                tokens = block(mixed, block_c).reshape(n, length, dim)
            else:
                tokens = block(tokens, block_c)

            if i + 1 == cfg.score_after:
                patch_tokens = tokens[:, 1:] if has_token else tokens
                score = self.readout(patch_tokens, self.score_proj, self.score_conv, skip, grid)

        patch_tokens = tokens[:, 1:] if has_token else tokens
        residual = self.readout(patch_tokens, self.residual_proj, self.residual_conv, skip, grid)
        return torch.cat([residual, score], dim=1)
