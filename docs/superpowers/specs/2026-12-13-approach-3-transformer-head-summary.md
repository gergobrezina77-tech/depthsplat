# Approach 3: Budget-Aware Transformer Head (Design Summary)

Status: summary, 2026-12-13. Not yet a full design (builder check pending). Shared copy:
https://claude.ai/artifact/32z5Y16XAPWfD9zz3XdRrW

## Intent

Approach 3 replaces the A2 U-Net head with a transformer head that knows the budget `k`. It keeps
A2's job and setup unchanged: on fully frozen DepthSplat, predict a residual on the 37 raw Gaussian
channels plus one keep score per Gaussian, then keep the top `N_k = floor(k * V * H * W)`.

Two goals, both set by the team:

- **Budget awareness:** `k` goes into the transformer as a special token. The head predicts the
  best Gaussians for that budget, then we cut. `k` is an input at inference too, so one head serves
  any budget the user asks for.
- **Architecture test:** measure how much the transformer itself buys over the U-Net, separately
  from the gain of knowing `k`.

The A2 rules carry over: no DepthSplat weight updates, photometric supervision only, hard budget,
held-out validation with zero scene overlap, and the same splits and view indices for every method.

## What A2 Taught Us

A2 is limited by what its head can see, not by its size.

| Finding | Evidence | Consequence for Approach 3 |
| --- | --- | --- |
| More capacity alone does not help | 3.26M "deep5" U-Net = 1.2M U-Net within ±0.13 dB (DL3DV test129, 6 views) | A transformer that only adds parameters will likely not gain anything either |
| The score barely beats a random cut | At k ≥ 0.25, `refine` ≈ `refine_random` (corrected Gaussians, random cut) | Keep `refine_random` as the main diagnostic |
| Corrections ignore the budget | k=1 is 2.47 dB below frozen DepthSplat on RE10K; p99 scale ratio ×5.4 | Budget conditioning (k token) targets this directly |
| The U-Net sees one view at a time | Per-view conv over `[BV, 38, H, W]` | Cross-view attention can drop duplicate copies of the same surface across views |
| Richer inputs are free | A forward pre-hook on `gaussian_head` reads its full input: regressor output, image, upsampled backbone features, match probability (`src/model/encoder/encoder_depthsplat.py:230-238`) | Variant axis: 38 ch vs. full features, no upstream edit |

Token count is the main cost. One token per pixel is impossible: DL3DV at 10 views of 256×448 is
1.15M Gaussians. The RTX 2080 Ti (sm_75) has no FlashAttention-2, so attention memory is measured
first (ticket 0).

## Budget Conditioning

The budget enters as one extra token: `log k` → Fourier features → MLP → a `d`-dim embedding that
every patch token can attend to. The head then predicts residual + score for all Gaussians, and the
hard top-`N_k` cut follows as in A2.

- **Training:** `k ~ U[0.01, 1]` as in A2, Gumbel top-k straight-through mask, mask rasterizer,
  MSE + 0.05 LPIPS. The same sampled `k` feeds both the token and the cut.
- **Inference:** the target `k` is passed in. The backbone runs once per scene; only the head runs
  again per budget (5 head passes for the eval budgets 0.05 / 0.1 / 0.25 / 0.5 / 1.0).
- **Cuts are no longer nested.** A2's cuts were nested ("matryoshka"): one ranking served every
  budget, so the top 5% sat inside the top 10%. With `k` as input the ranking can change per
  budget. This is intended; the results doc states it.
- **Stronger alternative (ablation):** adaLN-zero, a per-block scale and shift computed from the
  `k` embedding and initialized to zero, as in diffusion transformers. A token can be ignored by
  attention; adaLN cannot.

## Architectures

All three architectures get built, behind one head interface, plus the U-Net as control. A is the
recommended main candidate: it is mostly attention, so it tests the architecture cleanly, and
cross-view attention can be switched off.

| | A. Patch transformer, alternating attention | B. U-Net + transformer bottleneck | C. Windowed transformer (Swin-style) | U-Net control |
| --- | --- | --- | --- | --- |
| Shape | Conv stem → 8×8 patch tokens → blocks that alternate per-view and all-view attention, `k` token in every block → unpatchify + full-res skip → 38 ch | A2 U-Net; attention + `k` token only at 1/8 resolution | Shifted-window attention at every scale, `k` token per window | A2 `ScoreHead`, `k` via FiLM |
| Tests the architecture | Cleanly: mostly attention | Weakly: mostly convs | Yes | Baseline |
| Cross-view | Yes; per-view-only is one flag | Yes, at the bottleneck | Hard (windows are per view) | No |
| Tokens (2 views at 256² / 10 views at 256×448) | 2k / ~18k | 8× fewer | Full resolution, most memory | none |
| Effort | New module | Reuses `score_head.py` | Most code, slowest on a 2080 Ti | Small: FiLM layers |

Architecture A:

```
Frozen DepthSplat (gaussian_head input: 38 ch or full backbone features)
        │
   Conv stem (full-res features) ─────────────────────┐ skip
        │                                              │
   Patchify 8x8 (+ view embedding, 2D position)        │
        │                                              │
   L transformer blocks  ◄── Budget token (log k → Fourier → MLP)
   (per-view ⇄ all-view attention)                     │      │
        │                                              │      │ same k sets N_k
   Unpatchify + full-res skip ◄────────────────────────┘      │
   (38 ch: 37-ch residual, zero init, + score)                 │
        │                                                      │
   raw + residual → adapter → keep top N_k by score ◄──────────┘
```

Only the transformer blocks and the budget token are new; stem, unpatchify and the cut follow A2.
Per-view-only attention is the same blocks with the all-view step switched off.

## Variant Grid

Every variant is one config value behind a shared head interface (`approach3.head=...`), so
variants can be built in parallel and compared in the same eval. The full grid is too large to
train; the funnel below picks which cells run.

| Axis | Variants | Question it answers |
| --- | --- | --- |
| Head architecture | U-Net (A2 control), A, B, C | Does the architecture matter? |
| Budget conditioning | none, `k` token, adaLN-zero, token + adaLN; U-Net: FiLM | Does knowing `k` fix inflation and the k=1 drop? |
| Attention scope (A, B) | per view only, across views | Does cross-view reasoning help? |
| Head input | 38 ch (as A2), full `gaussian_head` input (backbone features + match probability) | Is the head starved of information? |
| Patch size (A) | 8, 16 | Cost vs. detail; 16 needs 4× fewer tokens at DL3DV 10 views |

The control is the 2×2 {U-Net, transformer} × {no `k`, `k`}. Without the U-Net + `k` cell, a gain
cannot be credited to the transformer or to the budget input.

## Funnel and GPU Cost

Code can be written in parallel by subagents; GPU time cannot. Variants pass through four stages
and only the best reach full runs.

```
S0 gates ──► S1 architectures ──► S2 ablations ──► S3 full runs
tests +       4 heads x k token    conditioning,     30k steps,
1-scene       5k steps, RE10K 2v   scope, input,     RE10K + DL3DV
overfit                            patch size
gate: G1      keep the best head   keep best 1-2     test eval vs. baselines
```

| Stage | Runs | GPU time (one 2080 Ti) |
| --- | --- | --- |
| S0 gates | tests + 1-scene overfit per variant, ~30-45 min each | together with S1: ~1 day |
| S1 architecture screen | 4 architectures × `k` token, ~5k steps RE10K 2 views, ~1.5 h each | together with S0: ~1 day |
| S2 ablations | conditioning, attention scope, head input, patch size on the S1 winner | ~1 day |
| S3 full runs | best 1-2 configs, 30k steps | ~7.5 h per RE10K 2-view run, ~20 h per DL3DV 10-view run |

Total ≈ 4-5 GPU days on one GPU. 3 GPUs are available: S1 runs its 4 heads in ~2 rounds instead of
4, S2 widens to 3 ablations at once, and S3 runs RE10K and DL3DV in parallel, about 2 days end to
end. Times come from A2 runs; transformer heads may be slower per step, which ticket 0 measures.

## Open Questions and Next Steps

- [ ] Confirm the 3 training GPUs: are they all 11 GB RTX 2080 Ti (memory limits and step times
      assume so)?
- [ ] Ticket 0 (spike): PyTorch memory-efficient attention at ~18k tokens in fp16 on the 2080 Ti
      (sm_75 support is unverified).
- [ ] Full written design under `docs/superpowers/specs/`, reviewed by a builder check.
- [ ] Ticket board with dependencies for parallel subagent implementation: shared head interface
      and k-sampling first, then one ticket per architecture and per conditioning type.
