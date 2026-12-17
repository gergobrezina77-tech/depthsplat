# Approach 3: free Gaussian means (design, short)

Status: approved 2026-12-17 (option B, single `max_offset` knob; extended the same day to the U-Net head, so the knob
lives in `approach2`). Branch `approach3-free-means`, spun off
`approach3-transformer-head` at `ead5a49`.

## Why

DepthSplat places every Gaussian on its pixel's ray at the backbone's depth; only a sub-pixel xy offset
(`sigmoid`, at most ±0.5 px) is learned (`encoder_depthsplat.py`, `gaussian_adapter.py`). The A2/A3 refine head
corrects the 37 raw channels but never the depth, so it cannot fix depth errors or move kept Gaussians into the gaps
a budget cut leaves. R2 already grows Gaussians at low k; this lets it move them too.

## Approaches considered

| | Movement | Verdict |
|---|---|---|
| A: depth along the ray | `depth' = depth · exp(r · tanh(δ))` | fixes depth only; rejected |
| **B: free 3D offset** | `mean += R_c2w · (r · depth · tanh(δ_xyz))`, box of ±r·depth per camera axis | **chosen**: superset of A, can fill gaps sideways |

The bound is relative to depth, so it does not depend on each scene's arbitrary scale.

## Design

- Config: `approach2.max_offset: float = 0.0` (≥ 0, refine mode only), for U-Net and transformer heads. 0 reproduces
  today's behaviour bit for bit and keeps old checkpoints valid (stored as `a2_max_offset`; missing counts as 0).
- Heads: with `max_offset > 0` both heads get 3 more zero-initialised output channels (transformer: residual readout;
  U-Net: last conv), so training starts at zero offset. Output order: 37 residual, 3 offset, 1 score.
- Refine hook: appends `max_offset · tanh(offset)` (relative camera-space offset) after the 37 corrected channels.
- Backbone (`encoder_depthsplat.py`): if the `gaussian_head` output has 3 channels more than the Gaussian parameters,
  they are the relative offset; multiplied by the depth and passed to the adapter. Any other channel count raises.
- Adapter (`gaussian_adapter.py`): optional `offsets` (camera space, absolute) rotated by the camera-to-world rotation
  and added to the means. The backbone stays frozen; only the head predicts offsets.
- Logging: `refine/offset_rel_abs` (mean |offset| / depth) and `refine/offset_rel_max`.
- Rung configs `r0f`, `r1f`, `r2f`: R0/R1/R2 + `approach2.max_offset: 0.1`.

## Tests

`max_offset=0` gives bit-identical means and a 38-channel head; the offset never exceeds `r · depth` per camera axis;
a fresh head yields exactly the frozen means; an old checkpoint without the key loads as `max_offset=0`;
negative `max_offset` and a wrong channel count raise.

## Implementation steps

1. Config field + validation + checkpoint default; tests.
2. Adapter `offsets` argument; test against a hand-computed mean.
3. Encoder split of the extra channels (both adapter call paths); head channels; hook; tests (GPU test end to end).
4. Logging, `r2f` config, 50-step smoke only after the user's go-ahead.

## Left to the builder

Score-mode heads are not covered (refine mode only). No training run without the user's go-ahead.
