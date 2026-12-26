import torch
import torch.nn.functional as F
from torch import nn


def _double_conv(c_in: int, c_out: int, norm: bool) -> nn.Sequential:
    # Two 3x3 convs with GELU; norm=True puts a GroupNorm after each conv so scale changes cannot compound.
    # Without norm the layer indices stay those of the checkpoints trained before.
    layers = []
    for c in (c_in, c_out):
        layers.append(nn.Conv2d(c, c_out, 3, padding=1))
        if norm:
            layers.append(nn.GroupNorm(8, c_out))
        layers.append(nn.GELU())
    return nn.Sequential(*layers)


class ScoreHead(nn.Module):
    """Small U-Net: per-pixel features [n, c, h, w] -> [n, out_channels, h, w] (score logits by default)."""

    def __init__(
        self,
        in_channels: int = 38,
        channels: list[int] = [32, 64, 96, 128],
        out_channels: int = 1,
        zero_init_channels: int = 0,
        norm: bool = False,
        down_norm: bool = False,
    ):
        super().__init__()
        self.num_levels = len(channels)
        self.divisor = 2 ** (self.num_levels - 1)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels[0], 3, padding=1),
            nn.GroupNorm(8, channels[0]),
            nn.GELU(),
        )
        # Encoder levels at 1, 1/2, 1/4, 1/8; stride-2 convs go between them. down_norm=True adds a GroupNorm
        # after each: else its gain multiplies with the next conv's, which overflowed FP16 in the first r0f run.
        self.enc = nn.ModuleList(_double_conv(c, c, norm) for c in channels)
        downs = [
            nn.Conv2d(channels[i], channels[i + 1], 3, stride=2, padding=1)
            for i in range(self.num_levels - 1)
        ]
        self.down = nn.ModuleList(
            nn.Sequential(conv, nn.GroupNorm(8, conv.out_channels)) if down_norm else conv for conv in downs
        )
        # Decoder: bilinear upsample, concat skip, two convs.
        self.dec = nn.ModuleList(
            _double_conv(channels[i + 1] + channels[i], channels[i], norm)
            for i in range(self.num_levels - 1)
        )
        self.out = nn.Conv2d(channels[0], out_channels, 1)
        # First output rows start at exactly zero (residual channels).
        with torch.no_grad():
            self.out.weight[:zero_init_channels].zero_()
            self.out.bias[:zero_init_channels].zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        if h % self.divisor or w % self.divisor:
            raise ValueError(f"h and w must be divisible by {self.divisor}, got {h}x{w}")
        x = self.stem(x)
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(x)
            if i < self.num_levels - 1:
                skips.append(x)
                x = self.down[i](x)
        for i in reversed(range(self.num_levels - 1)):
            x = F.interpolate(x, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.dec[i](torch.cat([x, skips[i]], dim=1))
        return self.out(x)
