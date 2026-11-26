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

### The formula

AdamW (as in `torch.optim.AdamW`) runs these four lines at every optimizer step `t`, separately for every
single weight `θ`:

```
g_t  = dLoss/dθ                                   gradient of this step (after unscale and clip)
m_t  = β1 · m_{t-1} + (1 - β1) · g_t              1st moment: running mean of g     ("exp_avg")
v_t  = β2 · v_{t-1} + (1 - β2) · g_t²             2nd moment: running mean of g²    ("exp_avg_sq")
θ_t  = θ_{t-1} - lr·λ·θ_{t-1} - lr · m̂_t / (sqrt(v̂_t) + eps)
```

`m̂_t = m_t / (1 - β1^t)` and `v̂_t = v_t / (1 - β2^t)` are bias corrections for the first steps. After a
few thousand steps they are ~1 (at `t = 2,659`: 1.00 and 0.93), so below `m̂ ≈ m` and `v̂ ≈ v`.

### What each variable does

| Variable | Meaning | Our value | Role in the instability |
|---|---|---|---|
| `g` | gradient of this step | normal 0.053 (total norm), spike 0.82 | the trigger: a gradient much larger than this weight's history |
| `m` | momentum: average of recent `g` (memory ~10 steps) | | sets the step **direction**; keeps pushing after `g` is gone |
| `v` | average of recent `g²` (memory ~1,000 steps) | median 9.8e-13 | sets the step **scale**: the yardstick "how big is a normal `g` for this weight" |
| `sqrt(v)` | typical gradient size of this weight | deep layers 4.5e-7 to 7.5e-6 | the denominator; when tiny, any `g` looks huge |
| `m / sqrt(v)` | step in units of `lr` | normal ~0.23, spike up to 3.16 | the actual amplifier: jumps ~13x on a spike |
| `β1` | how slowly `m` forgets | 0.9 | `1 - β1 = 0.1`: a spike enters `m` at 10% and stays ~10 steps |
| `β2` | how slowly `v` forgets | 0.999 | `1 - β2 = 0.001`: a spike enters `v` at only 0.1%, so the yardstick reacts too slowly |
| `eps` | floor of the denominator | 1e-8 | could cap the step, but only if `sqrt(v)` were below ~`eps` |
| `lr` | step size | 2.95e-4 | multiplies everything; was near its OneCycle peak |
| `λ` | weight decay | 0.01 | `lr·λ·θ` ≈ 3e-7 per step: negligible here |

### The deduction

1. **The step size is `lr · m / sqrt(v)`, not `lr · g`.** Adam divides the gradient average `m` by the
   gradient size `sqrt(v)`. The absolute size of `g` cancels; only the ratio counts. This is Adam's
   strength: a layer with tiny gradients learns as fast as one with large gradients.
2. **In normal training the ratio is small.** Normal gradients are noisy: their signs flip from step to step,
   so `m` (the average) mostly cancels out, while `v` (the average of the *squares*) does not. For pure noise,
   `|m| / sqrt(v)` ≈ `sqrt((1-β1)/(1+β1))` ≈ 0.23: each weight moves ~0.23 `lr` per step, in random
   directions that mostly cancel over time.
3. **Quiet weights get a tiny `v`.** A weight that receives tiny gradients for a long time gets a tiny `v`,
   because `v` simply averages `g²`. Nothing wrong yet: the ratio in step 2 does not depend on the size.
4. **A spike makes the ratio saturate.** Let `r = |g| / sqrt(v_old)` be how many times larger the new gradient
   is than this weight's usual gradient. Assume `m_old ≈ 0` (noise). Then the new step in units of `lr` is

   ```
   m / sqrt(v) = 0.1·g / sqrt(0.999·v_old + 0.001·g²)  =  0.1·r / sqrt(0.999 + 0.001·r²)
   ```

   | `r` (spike vs. history) | 1 | 3 | 10 | 30 | 100 | ∞ |
   |---|---|---|---|---|---|---|
   | step (x `lr`) | 0.10 | 0.30 | 0.95 | 2.18 | 3.02 | 3.16 = `0.1/sqrt(0.001)` |

   The cause is the mismatch of `1 - β1 = 0.1` and `1 - β2 = 0.001`: the numerator `m` takes in 10% of the
   spike at once, the denominator `v` only 0.1%. So for one step the yardstick `sqrt(v)` still says "gradients
   here are tiny", while `m` already contains a large gradient. The step jumps to ~3 `lr`, ~13x the normal
   0.23 `lr`, and it points in a consistent direction (that of the spike) instead of a random one.
5. **Many quiet weights jump together.** One spike reaches all weights through the same backward pass. Every
   weight with a large `r` takes this ~3 `lr` step at the same moment, each along its own gradient. One step
   per weight is small, but together they form one large, coordinated move of the whole network.
6. **Gradient clipping barely helps.** Clipping scales the whole `g` by a factor `c ≤ 1`, so `r` becomes
   `c·r`. The history `v_old` was built from small, unclipped gradients, so it stays tiny. With `r = 100` and
   `c = 0.6` the step is still 2.8 `lr` (`r = 60`). Clipping protects plain SGD (`step = lr·g`), not Adam.
7. **Momentum repeats the step.** If `g` drops to 0 after the spike, `m` shrinks by `β1 = 0.9` per step and
   `v` by only `β2 = 0.999`. So the step after `k` more steps is still ~`3.16 · 0.9^k` `lr`. Summed up, one
   spike moves each weight by ~32 `lr` in total (`3.16 / (1 - 0.9)`), and ~2/3 of that comes *after* the
   spike step itself.
8. **Deep networks multiply the move.** If every one of `L` stacked layers changes its output by a factor
   `(1 + δ)` in a coordinated direction, the network output changes by ~`(1 + δ)^L`. For `L = 14`:
   `δ = 0.1` gives 3.8x, `δ = 0.3` gives 39x. A normalization layer divides each layer's output by its own
   scale and so resets this product; a layer without normalization passes it on.
   This is idealized: not every coordinated change multiplies. Scaling all hidden convs of our head by 1.5
   changes its output only 1.75x (GELU and the stem `GroupNorm` absorb part). What multiplies is a change
   along the gradient, i.e. each weight moved in the direction that grows the output, which is the direction
   of a spike step. Measured in the table under Fixes.
9. **It can feed itself.** A bad output gives a large loss and a new spike, and the next step is again
   ~3 `lr`. In large language models this shows up as sudden "loss spikes" (Molybog et al. 2023).
10. **`eps` is the only floor.** The denominator is `sqrt(v) + eps`. If `sqrt(v)` is much larger than `eps`,
    `eps` does nothing. If `eps` is at least as large as the quiet weights' `sqrt(v)`, the step becomes
    `lr · m / eps`, which is small for small `m`: quiet weights then move slowly again, as in plain SGD.
    The default `eps = 1e-8` sits below almost every `sqrt(v)`, so it protects nothing.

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
   all at once and coordinated. Clip 0.5 scales the spike only by `c = 0.5 / 0.82 = 0.61`, which leaves
   weights with a large `r` near the maximum step (general step 6).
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

**Implemented 2026-11-26 (1 + 2 + 3).** On by default in `config/approach2/{re10k,dl3dv}_small.yaml`:

- `approach2.head_norm=true`: `GroupNorm(8, c)` after every conv of the double convs
  (`src/approach2/score_head.py`), +2,048 params. Checkpoints store `a2_head_norm`; heads trained before
  have none and need `approach2.head_norm=false` (`check_head_mode` in `src/approach2/build.py` says so).
- `approach2.adam_eps=1e-6`: set in `ModelWrapperA2.configure_optimizers`, and in `on_load_checkpoint` so a
  resumed run uses it instead of the eps saved with the optimizer state.
- Safety net in `ModelWrapperA2.on_before_optimizer_step`: raises `RuntimeError` (job log `exit=1`) when the
  AMP loss scale drops below 1 or any head weight is non-finite. In this run the scale (128 at step 2,679,
  halving every step) fell below 1 at about step 2,687, ~140 steps before the NaN update.
- Tests: `tests/approach2/test_stability.py`, plus new cases in `test_score_head.py` and `test_config.py`.

CPU check of fix 1 (`nan_debug/review/rv/amp_norm.py` → `amp_norm.out`, same method as `amp.out`; the unit
test `test_norm_stops_amplification_through_the_layers` checks the same on a smaller input): every weight moved by 9.3e-4 per step in the direction that grows the output, growth of mean
`|delta|`:

| Head | 1 step | 5 steps | 10 steps | 20 steps |
|---|---|---|---|---|
| step-2,000 weights, no norm | 1.43x | 7.95x | 8.2e5x | 4.3e12x |
| step-2,000 weights + `GroupNorm` | 1.65x | 2.78x | 3.66x | 5.15x |
| random init, no norm | 1.04x | 615x | 2.8e8x | 1.6e14x |
| random init + `GroupNorm` | 1.11x | 1.8x | 2.16x | 2.82x |

With norm the growth is roughly linear in the steps instead of exponential. The "+ `GroupNorm`" rows put the
trained conv weights into the norm head unchanged (fresh norm layers), so they show the architecture, not a
trained norm head.

## Next Step

Replay steps 2,000 → 2,700 from `epoch_2-step_2000.ckpt` on the rebuilt batch order
(`nan_debug/review/rv/order.pkl`), logging every step. Once unchanged (does the blow-up return?), once with
`eps=1e-6` (does it vanish?). ~25 min GPU each. The `GroupNorm` change needs a fresh run.

## Side Finding

`src/dataset/dataset_dl3dv.py:266,270` drops scenes only if a camera translation is `> 1e3`, without `abs()`.
About 0.3% of DL3DV train scenes have outlier frames 60-500 units away that pass into training. Not the cause
here, but worth fixing.
