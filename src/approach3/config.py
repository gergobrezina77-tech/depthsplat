from dataclasses import dataclass, field

from dacite import Config, from_dict
from omegaconf import DictConfig, OmegaConf


@dataclass
class TransformerHeadCfg:
    dim: int = 128
    depth: int = 4
    heads: int = 4
    patch: int = 8
    stem_channels: int = 32
    score_after: int = 2  # blocks before the score branch splits off
    mlp_ratio: int = 4
    n_freqs: int = 16
    max_views: int = 16
    cond: str = "none"  # k input: "none", "token" or "adaln"
    k_target: str = "none"  # blocks that see k: "none", "residual" or "all"
    scope: list[str] = field(default_factory=lambda: ["per_view"] * 4)  # per block: "per_view" or "all_view"
    max_offset: float = 0.0  # free means: camera-space offset bound, fraction of depth (0 = on the ray at depth)

    def k_blocks(self) -> list[bool]:
        # Per block, whether k is active.
        if self.k_target == "none":
            return [False] * self.depth
        if self.k_target == "all":
            return [True] * self.depth
        return [i >= self.score_after for i in range(self.depth)]

    @property
    def takes_k(self) -> bool:
        return self.k_target != "none"


def load_approach3_cfg(cfg_dict: DictConfig, required: bool = False) -> TransformerHeadCfg:
    # Reads the `approach3:` key; missing key falls back to defaults unless required.
    sub = cfg_dict.get("approach3", None)
    if sub is None and required:
        raise ValueError("approach2.head_arch=transformer needs an approach3 section, e.g. +approach3=r1")
    data = {} if sub is None else OmegaConf.to_container(sub, resolve=True)
    cfg = from_dict(TransformerHeadCfg, data, config=Config(strict=True))
    if cfg.cond not in ("none", "token", "adaln"):
        raise ValueError(f"approach3.cond must be none, token or adaln, got {cfg.cond!r}")
    if cfg.k_target not in ("none", "residual", "all"):
        raise ValueError(f"approach3.k_target must be none, residual or all, got {cfg.k_target!r}")
    if (cfg.cond != "none") != (cfg.k_target != "none"):
        raise ValueError("approach3.cond and approach3.k_target must both be none or both be set")
    if cfg.k_target == "residual" and cfg.score_after == cfg.depth:
        raise ValueError("approach3.k_target=residual needs score_after < depth, else no block sees k")
    if len(cfg.scope) != cfg.depth:
        raise ValueError(f"approach3.scope needs one entry per block ({cfg.depth}), got {len(cfg.scope)}")
    if any(s not in ("per_view", "all_view") for s in cfg.scope):
        raise ValueError(f"approach3.scope entries must be per_view or all_view, got {cfg.scope!r}")
    if not 1 <= cfg.score_after <= cfg.depth:
        raise ValueError(f"approach3.score_after must be in [1, {cfg.depth}], got {cfg.score_after}")
    if cfg.max_offset < 0:
        raise ValueError(f"approach3.max_offset must be >= 0, got {cfg.max_offset}")
    if cfg.dim % cfg.heads != 0 or (cfg.dim // cfg.heads) % 8 != 0:
        raise ValueError(
            f"approach3.dim / heads must be an integer multiple of 8, got dim={cfg.dim}, heads={cfg.heads}"
        )
    return cfg
