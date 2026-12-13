# Approach 3: Transformer Head Ablation Ladder (Design)

Status: draft for approval, 2026-12-13. Builds on
`2026-12-13-approach-3-transformer-head-summary.md`. Scope: implementation and overfit runs only;
large training runs are scheduled separately later.

## Intent

Replace the A2 U-Net `refine` head with a small transformer head and measure each change on its
own. One configurable head package holds every transformer variant; each rung of the ladder changes
exactly one setting compared with the rung before.

Everything else stays A2: frozen DepthSplat, 37-ch residual + 1 score per Gaussian, hard top-`N_k`
cut, photometric loss only, held-out validation with zero scene overlap.

## Decisions (user)

- Many transformer variants live in **one new head package**, selected by config.
- **Clean ablation ladder**: first the plain transformer with nested cuts, then `k` conditioning,
  then non-nested cuts, etc. R2 (nested + `k`) is in.
- Start with **T1-sized** heads: 4 simple transformer blocks.
- **Overfit protocol** for every rung: 1 training scene, held-out validation set, the view count
  and precision of the large run, **6000 steps**.
- R0 is rerun with today's U-Net recipe (`head_norm`), 6k steps (launched 2026-12-13, see below).

## Ladder

| Rung | Head | `k` input | Cuts | Changed vs. rung before |
| --- | --- | --- | --- | --- |
| R0 | A2 U-Net `refine`, `head_norm` | none | nested | baseline |
| R1 | ViT per-view ×4 | none | nested | architecture |
| R2 | ViT per-view ×4 | token, residual path only | nested | `k` input |
| R3 | ViT per-view ×4 | token, all outputs | non-nested | ranking may change with `k` |
| R4 | ViT per-view ×4 | adaLN-zero | non-nested | how `k` enters (token → LayerNorm) |
| R5 | ViT per-view/all-view ×2 | best of R3/R4 | non-nested | cross-view attention |

Each rung is one config file `config/approach3/r<N>.yaml` on top of the overfit recipe.

## Head Package `src/approach3/`

```
raw 37 ch + log-depth (38 ch, as A2)            [BV, 38, H, W]
  │
  conv stem 3x3 → 32 ch, GN, GELU ───────────────────────┐ full-res skip
  │                                                       │
  patchify: conv 8x8 stride 8 → d=128, fixed 2D sin-cos   │
  │                                                       │
  [budget token: log k → Fourier (16 freq) → MLP → d]     │
  │                                                       │
  4 × pre-LN block (MHSA 4 heads, MLP ×4)                 │
  │                                                       │
  linear d → 8·8·32, pixel shuffle                        │
  │                                                       │
  concat skip, conv 3x3 → 38 ch ◄─────────────────────────┘
  (first 37 = residual, zero init; last = score)
```

- `head.py`: `TransformerHead(cfg)`, same output contract as `ScoreHead` (`[BV, 38, H, W]`).
- `blocks.py`: pre-LN block; `cond: none | token | adaln` and `scope: per_view | all_view`.
  adaLN-zero: scale, shift and gate per block from the `k` embedding, zero-initialized, so each
  block starts as identity (DiT).
- `budget.py`: `log k` → Fourier features → MLP.
- Settings: `dim` 128, `depth` 4, `heads` 4, `patch` 8, `cond`, `scope` (list per block for R5),
  `k_target: none | residual | all`.
- **R2 (`k_target=residual`)**: blocks 1-2 run without `k` and a separate readout gives the score;
  blocks 3-4 add the budget token and give the residual. The ranking never sees `k`, so cuts stay
  nested. R1 uses the same two readouts with `k` off, so R1 → R2 only adds the token.
- **All rungs R1-R5 share the two readouts** (score after block 2, residual after block 4);
  `k_target` only chooses the blocks where `k` is active: none, blocks 3-4, or all blocks.
- Sizes: d=128 gives ≈1.5M params (R4 with adaLN ≈1.9M), close to the 1.2M U-Net.
- Attention runs through `F.scaled_dot_product_attention` forced to the memory-efficient backend
  (`sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)`), so a silent fallback to the math kernel raises
  instead of using ~1 GB more per block. Checked on the 2080 Ti (torch 2.4.0, sm_75), fp16 fwd+bwd
  of one attention layer (4 heads × 32): per-view 10×1,793 tokens +41 MiB (math kernel: +988 MiB),
  all-view 17,930 tokens +10 MiB (math kernel: OOM).

## Changes to A2 Code

- `Approach2Cfg.head_arch: unet | transformer` (default `unet`); transformer needs
  `head_mode=refine`. Transformer settings in an `approach3:` config section.
- `k` is sampled **before** the encoder call and passed to the refine hook; the same `k` sets
  `N_k` (today it is sampled after the head, `src/approach2/training.py:18`).
- When the head takes `k`: validation and eval run one encoder + head pass per budget, so
  `refine`, `refine_random` and `refine_opacity` at `k` use the Gaussians corrected for that `k`.
  Without `k` (R0, R1) the current single pass stays.
- Checkpoints store `a2_head_arch` and the transformer settings; `check_head_mode` refuses a
  mismatch.

## Overfit Protocol (every rung)

From `refine_overfit1_dl3dv_10v_heldout_15k` and the 10-view full run `refine_dl3dv_10v_t2_acc3_30k`:

| Setting | Value |
| --- | --- |
| Script | `scripts/a2_overfit1_dl3dv.sh` + rung config |
| Train data | 1 DL3DV scene, 10 context + 2 target views (`assets/evaluation_index_a2_dl3dv_overfit1_10v.json`), no augmentation |
| Validation | `dl3dv_val10`, 10 held-out scenes at 10 views, every 100 steps |
| Steps | 6000, OneCycle LR 3e-4, AdamW eps 1e-6 |
| Precision | `16-mixed`, fp32 adapter/mask/rasterizer/loss |
| Budget | `k ~ U[0.01, 1]`, Gumbel top-k, MSE + 0.05 LPIPS |
| Batch | 1, no accumulation (Claude's call, as the existing overfit runs) |

Cost: U-Net ~1.2 h per rung (1.43 it/s). R5 at 10 views attends over 17,930 tokens; it gets a
memory check before its run.

R0 run: `outputs/approach3/r0_unet_overfit1_dl3dv_10v_6k` in `~/projects/depthsplat-a2`, tmux
`a3_r0_unet_6k`, commit 8b2e1d9, launched 2026-12-13 17:58.

## Verification

1. Unit tests per variant: output shape at 256×448; residual exactly zero at init; R2 score does
   not change with `k`; R3/R4 output changes with `k` after one step; adaLN-zero block is identity
   at init.
2. fp16 sanity as A2 G0, plus a 50-step memory smoke run per rung (`peak_memory_train.json`)
   before its 6k run. Budget: R0 peaks at 6.8 GB allocated / 9.5 GB reserved of 11 GB.
3. 6k overfit per rung; compare `val/psnr@k`, `val/psnr_minus_random@k`,
   `val/psnr_full_minus_frozen` and refine stats against R0.

## Calls Made by Claude (check these)

- d=128, fixed sin-cos position, no view embedding for per-view rungs (R5 adds one).
- Eval reruns the encoder per budget instead of caching its output.
- Head code in a new `src/approach3/`; training and eval reuse `src/approach2/` via `head_arch`.
- Overfit batch 1 without gradient accumulation.
- Work on a new branch `approach3-transformer-head` in its own worktree.
