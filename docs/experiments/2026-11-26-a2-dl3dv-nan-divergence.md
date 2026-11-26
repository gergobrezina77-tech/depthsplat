# Approach 2: Why the DL3DV 6-View Refine Run Died

Date: 2026-11-26. Branch `approach2-score-head` (worktree `~/projects/depthsplat-a2`).
Run: `outputs/approach2/refine_dl3dv_6v_t2_acc3_30k/` (refine head, `16-mixed`, 6 context + 2 target views,
batch 1, gradient accumulation 3, lr 3e-4 OneCycle, AdamW eps 1e-8, gradient clip 0.5).
Evidence (scripts + outputs, gitignored): `outputs/approach2/refine_dl3dv_6v_t2_acc3_30k/nan_debug/`.

## Summary

The run stopped learning at optimizer step ~2,669 of 30,000 and wasted ~12 GPU hours before it was killed.
The trainable refine head blew up within 10 steps; DepthSplat itself (frozen) and the data were fine. The most
likely cause is an Adam instability, amplified by the head's deep unnormalized conv stack. A known FP16
`GradScaler` gap then wrote NaN into all weights ~160 steps later. Last usable checkpoint: `epoch_2-step_2000.ckpt`.

## Chain of Conclusions

1. **The run is dead from step ~2,669.** Validation PSNR is a constant 5.58 dB at every budget `k` from
   step 4,001 on (blank renders); it was 21.8 dB at step 2,667. All checkpoints from step 4,000 on have 100% NaN
   weights; step 2,000 is fully finite.

2. **The head's outputs exploded first; NaN came later.** Between logged steps 2,659 and 2,669 the head's
   corrections (`delta`, added to the 37 raw Gaussian channels before activation) grew ~400x while every value
   was still finite:

   | Mean \|delta\| | Step 2,659 | Step 2,669 |
   |---|---|---|
   | opacity logit | 1.87 | 793 |
   | scale | 0.97 | 416 |
   | rotation | 0.18 | 127 |
   | colour (SH DC) | 0.013 | 37 |

   What "exploded" means: the head outputs, per pixel, 38 channels: 37 corrections `delta` for the raw
   Gaussian channels plus 1 selection score. DepthSplat builds each Gaussian from `raw + delta`, *before*
   the activation functions. The TensorBoard tags `refine/delta_abs/<group>` are the mean of `|delta|` over all
   pixels for one channel group. Per group, at step 2,669:

   - **Opacity (channel 0, a logit):** `opacity = sigmoid(raw + delta)`. A shift of this size makes every
     Gaussian invisible: `refine/opacity_mean` fell from 0.545 to 6e-11 (DepthSplat alone: 0.177). This is
     the change that killed the render: black images, train PSNR 6.5 dB.
   - **Scale (channels 3:6):** `scale = clamp(softplus(raw + delta - 4), 1e-10, 0.1)`. Corrections of
     several hundred push every Gaussian against the clamp. The median size ratio new/old
     (`refine/scale_ratio/p50`) went from 2.15 to 0.0, so most Gaussians collapsed to near-zero size, and
     the max ratio fell to 1.0, so none grew.
   - **Rotation (channels 6:10, a quaternion):** it is normalized before use
     (`src/model/encoder/common/gaussian_adapter.py:72`), so a large correction means a random orientation
     rather than a large one.
   - **Colour (SH DC, channels 10/19/28):** colours far outside the image range. This is invisible anyway
     because opacity is ~0.
   - **Selection score (channel 37):** its spread across pixels (`train/score_std`) grew from 0.146 to 20.7.
     It is z-normalized before the budget cut, so it no longer mattered once the Gaussians were invisible.

3. **Only our head broke.** DepthSplat's weights are frozen and its opacity (`opacity_mean_frozen` 0.177)
   was normal at step 2,669. All 37 delta channels exploded together because they share one trunk and one
   final 1x1 conv.

4. **The data did not trigger it.** The batch order was rebuilt on CPU (matches all 87 scene names printed in
   the log). The batches of steps 2,655-2,675 are ordinary scenes. Corrupt DL3DV poses (outlier frames
   60-500 units away, frozen poses) did occur earlier, at steps 834-2,634, without any harm.

5. **There was no slow drift either.** Up to step 2,659: gradient norms in their usual range, no FP16 overflow,
   weights at step 2,000 small (max 0.19). The only warning sign is a gradient spike at step 2,659 (norm 0.82,
   the second largest of the run).

6. **Most likely trigger: Adam instability.** Adam divides each weight's update by the root of its recent squared
   gradients (`exp_avg_sq`). In the deep head layers this was ~1e-12 at step 2,000 (stem: ~1e-8). A layer with
   almost no gradient history treats any new gradient as large, so after the spike Adam moves *all* 1.19M
   weights by its maximum step (~1e-3) in the same direction, and momentum repeats it for several steps.
   Gradient clipping cannot stop this: Adam's step size does not depend on the gradient's magnitude.
   The same failure is known from large-model training as "loss spikes" (Molybog et al. 2023, *A Theory on
   Adam Instability in Large-Scale Machine Learning*).

7. **The head's design amplifies it.** The head (`src/approach2/score_head.py`) has one `GroupNorm` in the
   stem, then ~14 conv + GELU layers with no normalization, no residual additions, and an unbounded output.
   Aligned weight changes multiply through these layers. CPU test from the step-2,000 weights, worst-case
   steps of Adam's maximum size: 2.2x output after 2 steps, 8.6x after 5, 1e6x after 10; random directions
   0.99x. DepthSplat's own unnormalized Gaussian layers are only 4 convs deep.

8. **Nothing pulls it back.** With every Gaussian invisible, the rasterizer skips them all: the gradient is
   exactly 0 (logged at step 2,669). Momentum keeps drifting the weights; head activations overflow FP16;
   every following update is skipped and the loss scale halves each step (2^11 at 2,669 → 2^-143 at 2,829).

9. **A known FP16 gap then writes NaN.** Below a scale of 2^-128, `1/scale` overflows to inf
   (`torch/amp/grad_scaler.py:335`). The scaler checks the *scaled* gradients (all 0, finite), then multiplies
   0 x inf = NaN without flagging it; clipping spreads NaN to all gradients and AdamW writes NaN into every weight.
   Reproduced on CPU (`nan_debug/review/rv/gs.py`, `gs.out`); matches the checkpoints exactly (AdamW
   step counter frozen at 2,676, weights and both moments 100% NaN, no inf). From then on the run is unrecoverable.

10. **Why DL3DV and not RE10K (inference).** DepthSplat's opacity is lower on DL3DV (0.15 vs 0.45 on RE10K),
    so the head must make larger corrections; the effective batch is smaller (3 vs 4-6); lr was near its peak.
    No RE10K run ever had a sustained NaN.

## Adam Instability: The General Idea

1. **Adam's update.** For each weight, Adam keeps two running averages: `m` of the gradient (momentum,
   `beta1 = 0.9`) and `v` of the squared gradient (`beta2 = 0.999`). The update is
   `lr * m / (sqrt(v) + eps)`.
2. **Adam normalizes every weight separately.** Dividing by `sqrt(v)` (the weight's typical gradient size)
   makes each step roughly `lr` in size, no matter whether that weight's gradients are large or tiny. This is
   Adam's strength: slow layers learn as fast as busy ones.
3. **Quiet weights get a tiny `v`.** If a weight receives almost no gradient for a long time, `v` shrinks
   toward 0. It forgets slowly (half-life ~700 steps at `beta2 = 0.999`).
4. **Then a small gradient looks huge.** A sudden gradient `g` that is much larger than the weight's history
   raises `m` by `0.1 * g` and `v` by `0.001 * g^2`. Their ratio is ~3, so the step is ~3x `lr`, even if
   `g` is tiny in absolute terms. Only the relative size counts.
5. **Many quiet weights jump together.** When one spike reaches many such weights at once, all of them take
   this maximum step at the same moment, each in the direction of its own gradient. Individually each step
   is small; together they form one large, coordinated move of the whole network.
6. **Gradient clipping does not help.** Clipping scales `g` down, but Adam divides it by its own size again,
   so the step stays ~3x `lr`.
7. **Momentum repeats the step.** `m` decays only by 0.9 per step, so the same move is applied ~10 more
   times, even when the new gradients are small or zero.
8. **Deep networks multiply the move.** A coordinated change in every layer multiplies through the layers:
   the output can grow far faster than any single weight.
9. **It can feed itself.** Worse outputs give a worse loss and new spikes, so the next step is again large.
   In large language models this shows up as sudden "loss spikes" (Molybog et al. 2023).
10. **`eps` is the only floor.** If `sqrt(v)` is far below `eps`, the step shrinks. With the default
    `eps = 1e-8` the floor sits below almost every `sqrt(v)`, so it protects nothing.

## Adam Instability in Our Run

Numbers from `nan_debug/review/rv/ck.out` and `amp.out` (step-2,000 checkpoint) and TensorBoard.
Steps 1-5 are measured; steps 6-8 are the inference this report rests on (not yet replayed on GPU).

1. **Setup.** 1.19M trainable weights in `ScoreHead`; AdamW `lr` 2.95e-4 at that point (near the OneCycle
   peak of 3e-4), `betas (0.9, 0.999)`, `eps 1e-8`, `weight_decay 0.01`, clip 0.5.
2. **The deep head layers were "quiet".** Median `sqrt(exp_avg_sq)` at step 2,000: stem and `enc.0`
   1.4e-4 to 3.4e-4; deep layers `enc.2`, `enc.3`, `down.1`, `down.2`, `dec.1`, `dec.2` only 4.5e-7 to 7.5e-6.
   The overall median `exp_avg_sq` is 9.8e-13. So the deep layers are in the state of general step 3.
3. **`eps` did not protect them.** Their `sqrt(v)` (4.5e-7 to 7.5e-6) is still 45-750x larger than
   `eps` (1e-8).
4. **DL3DV made them quieter than RE10K.** The largest `exp_avg_sq` at step 2,000 is 3.3e-4 on DL3DV vs
   1.3e-2 on RE10K (40x smaller). DL3DV also used a smaller effective batch (3 vs 4-6), which makes single
   gradients noisier.
5. **The spike.** `train/grad_norm` at step 2,659 is 0.82, ~16x the usual 0.053 (median of steps
   1,500-2,700). The deep layers, compared with their own tiny history, saw an even larger jump.
6. **All weights jump together (general steps 4-6).** Each weight then moves by up to ~3 x 2.95e-4 ≈ 9e-4,
   all at once and coordinated. Clip 0.5 changes nothing, because Adam rescales the clipped gradient.
7. **The head's depth multiplies it (general step 8).** About 14 conv + GELU layers without normalization
   follow the stem's single `GroupNorm`. CPU test from the step-2,000 weights with steps of exactly this size,
   pointed in the worst direction: 2.2x output after 2 steps, 8.6x after 5, 1e6x after 10. Random directions:
   0.99x. Upper bound, but it shows how few steps are enough.
8. **The outputs blow up and the opacity channel is hit hardest.** On DL3DV, DepthSplat's opacity is low
   (`opacity_mean_frozen` ~0.15 vs ~0.45 on RE10K), so the head had already learned large opacity corrections
   (`delta_abs/opacity` 1.38 vs 0.54 on RE10K). The blow-up pushed them to 793 and `opacity_mean` to 6e-11.
9. **Momentum finishes the job (general step 7).** From step 2,669 every Gaussian is invisible and the
   gradient is exactly 0. AdamW still applied ~6 more updates from momentum alone (steps 2,669-2,674),
   moving the weights further, until the head's FP16 activations overflowed and the scaler skipped
   everything after that (conclusions 8-9).

## What Is Proven and What Is Not

| Claim | Status |
|---|---|
| Head outputs exploded at steps 2,659-2,669, finite | Proven (TensorBoard) |
| Frozen backbone and data not the trigger | Strong (opacity stat, replayed batch order) |
| NaN written later by the scaler gap | Proven (CPU reproduction + checkpoints) |
| Adam instability as the trigger | **Likely, not proven** (needs GPU replay) |
| Unnormalized depth as amplifier | Plausible (CPU worst-case test is an upper bound) |

## Fixes

| # | Change | Counters | Cost |
|---|---|---|---|
| 1 | `GroupNorm` in every double conv of the head | Amplification (step 7) | 2 lines; fresh run needed |
| 2 | AdamW `eps` 1e-8 → ~1e-6 | Trigger (step 6) | 1 config value |
| 3 | Safety net: stop when the loss scale < 1 or weights non-finite | Wasted GPU hours (steps 8-9) | Small; add in any case |
| 4 | Bound the output, e.g. `delta = c * tanh(out / c)` | Damage (step 2) | Small; can limit corrections |

Recommended: 1 + 2 + 3.

## Next Step

Replay steps 2,000 → 2,700 from `epoch_2-step_2000.ckpt` on the rebuilt batch order
(`nan_debug/review/rv/order.pkl`), logging every step. Once unchanged (does the blow-up return?), once with
`eps=1e-6` (does it vanish?). ~25 min GPU each. The `GroupNorm` change needs a fresh run.

## Side Finding

`src/dataset/dataset_dl3dv.py:266,270` drops scenes only if a camera translation is `> 1e3`, without `abs()`.
About 0.3% of DL3DV train scenes have outlier frames 60-500 units away that pass into training. Not the cause
here, but worth fixing.
