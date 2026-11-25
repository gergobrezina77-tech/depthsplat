# Approach 2: GPU Memory in 6-View Refine Training

Date: 2026-11-19. Branch `approach2-score-head` (worktree `~/projects/depthsplat-a2`).
Trigger: the 6-view run `outputs/approach2/refine_re10k_6v_acc6_30k/` crashed with a CUDA out-of-memory
error at optimizer step ~3,590 (03:30, ~2 h 10 min in).

"Memory" here means GPU memory (VRAM) of the RTX 2080 Ti: 10.57 GiB usable. Host RAM (30 GB) is not a constraint.

## 1. Summary

- In a **normal** 6-view step (batch 1) the peak is **6.7 GB**, and it comes from the **frozen encoder's
  cost volume** (~6.4 GB transient), not from rendering. Rendering 4 target views holds only ~0.5 GB.
- The crash was a **rare outlier scene**: the rasterizer needed ~2 GiB **per target view**, 20-30x
  more than any of the 360 target views profiled here. The scene is not known (it was not logged).
- Memory **does not depend on** the budget `k` or on gradient accumulation.
- Memory **grows with**: batch size x context views x matched neighbours (cost volume), context views
  (Gaussian count, head activations), target views (render buffers, LPIPS), and Gaussian screen size
  (rasterizer binning buffer), which the refine head inflates during training.

## 2. How the Numbers Were Measured

A scratch profiler ran single training steps (batch 1, fp16 autocast, as in training) outside Lightning
and recorded `torch.cuda.memory_allocated` / `max_memory_allocated` around each stage, plus the
rasterizer's per-Gaussian screen radius (`radii`) for every target view.

| Config | Context views | Head weights | Steps profiled |
|---|---|---|---|
| `v6_step2000` | 6 (boundedv2, gap 45-135) | crashed run, step 2000 | 60 |
| `v6_init` | 6 | untrained (zero correction = frozen DepthSplat Gaussians) | 30 |
| `v2_step30000` | 2 (bounded) | 2-view run `refine_re10k_30k`, step 30000 | 30 |

All use 4 target views, 256x256, the `re10k` train split. None of the 120 steps ran out of memory.

Terms used below:
- **Kept**: memory that stays allocated after a stage, mostly tensors saved for the backward pass.
- **Transient**: memory allocated and freed inside a stage; it counts toward the peak but not toward kept.
- **Tile pairs**: the rasterizer splits the image into 16x16-pixel tiles (16x16 = 256 tiles at 256x256)
  and stores one entry per (Gaussian, tile it overlaps). Approximated here from the radius as
  `(ceil(2r/16) + 1)^2`, capped at 256.

## 3. Results

### 3.1 One training step, stage by stage (MiB, median over steps)

| Stage | `v6_step2000` kept | `v6_step2000` peak | `v6_init` kept | `v2_step30000` kept | `v2_step30000` peak |
|---|---|---|---|---|---|
| Start (weights, batch) | 343 | | 343 | 265 | |
| Encoder + head forward | +836 | **6,712** | +836 | +280 | 1,352 |
| Render, 4 target views | +507 | 1,762 | +461 | +190 | 761 |
| Loss (MSE + LPIPS) | +613 | 2,684 | +613 | +613 | **1,727** |
| Backward | frees ~1,860 | 2,377 | frees ~1,810 | frees ~1,050 | 1,461 |
| **Step peak** | | **6,712** (max 6,712) | | | **1,727** (max 1,888) |

At 6 views the encoder stage sets the peak; at 2 views (batch 1) the LPIPS loss does.

### 3.2 Rasterizer, per target view

| | `v6_step2000` | `v6_init` | `v2_step30000` |
|---|---|---|---|
| Gaussians rendered per view | 393,216 | 393,216 | 131,072 |
| Kept per view, median / max (MiB) | 71 / 101 | 59 / 83 | 29 / 87 |
| Radius p50 / p99, median (px) | 5 / 17 | 3 / 10 | 6 / 47 |
| Largest radius seen (px) | 14,631 | 14,479 | 20,303 |
| Gaussians covering the whole image, median / max per view | 52 / 984 | 44 / 652 | 90 / 4,381 |
| Tile pairs, median / max (M) | 1.72 / 3.24 | 1.44 / 2.41 | 0.81 / 3.43 |

- The refine head makes Gaussians larger: p99 radius 10 → 17 px after 2k steps (6 views),
  47 px after 30k steps (2 views). Tile pairs grow accordingly (+19% median, +34% max at step 2000).
- Even so, a normal view costs < 0.1 GiB. Growth to the 2-view run's 30k level would still be small
  next to the encoder peak.

### 3.3 The crash

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.09 GiB. GPU 0 has a total capacity of 10.57 GiB of which 1.64 GiB is free. Including non-PyTorch memory, this process has 8.81 GiB memory in use. Of the allocated memory 8.50 GiB is allocated by PyTorch
```

- Raised in `_C.rasterize_gaussians` (forward), called from `training.py:20` → `mask_render.py:123`.
- 2.09 GiB of binning buffer ≈ 60-90 M tile pairs (24-36 bytes per pair: two `uint32` index arrays,
  two `uint64` key arrays, sort scratch). The largest profiled view had 3.24 M.
- 8.50 GB was allocated when the request came; a normal step holds ~2.2 GB at that point. The extra
  ~6 GB fits **three earlier target views of the same sample at ~2 GiB each**, so the crash likely hit the
  4th view and the whole sample (all its target views) was extreme, not one camera. This is an inference;
  the crashing scene was not logged (`print_log_every_n_steps: 100`).
- Likely causes, unverified: a scene where nearly all Gaussians project very large (e.g. depths far below
  the near plane, or a target camera inside the geometry), or non-finite covariances, whose radius
  computation can yield a full-image rectangle.

## 4. All Factors

### 4.1 Static (always allocated)

| Factor | Size | Note |
|---|---|---|
| CUDA context (non-PyTorch) | ~0.3 GiB | 8.81 − 8.50 GiB in the error message |
| Weights: DepthSplat small (38.3 M params) + head (1.19 M) + LPIPS VGG | 207 MiB | |
| Head gradients + AdamW state | ~14 MiB | 3 x 1.19 M fp32 values |
| Input batch | ~0.1 GiB | grows with context + target views |

### 4.2 Frozen encoder forward (transient, freed before rendering)

The **cost volume** dominates. For each context view, features of its matched neighbour views are warped
to `D` candidate depths and correlated with its own features
(`src/model/encoder/unimatch/mv_unimatch.py:503`):

`size = B x V x N x C x D x (H/4) x (W/4) x 4 bytes`, held twice at once (warped features + product)

| Symbol | Meaning | Value |
|---|---|---|
| `B` | batch size | 1 |
| `V` | context views | 6 |
| `N` | matched neighbours per view: `V−1` if `V ≤ 3`, else `local_mv_match` (= 2) nearest | 2 |
| `C` | feature channels | 128 |
| `D` | depth candidates (`num_depth_candidates`) | 128 |
| `H/4 x W/4` | feature resolution | 64 x 64 |
| 4 bytes | the tensor is fp32 under autocast (size matches fp32 exactly) | |

| Setting | One tensor | Measured transient |
|---|---|---|
| 2 views, batch 1 | 0.5 GiB | 1.09 GB |
| 6 views, batch 1 | 3.0 GiB | 6.37 GB |
| 6 views, batch 2 | 6.0 GiB | OOM (the 6.00 GiB request in the batch-2 smoke test) |
| 2 views, batch 6 (last night) | 3.0 GiB | same as 6 views, batch 1 |

So 6 views at batch 1 costs as much cost-volume memory as 2 views at batch 6, and is ~6x the 2-view
per-sample cost (`V x N`: 12 vs 2).

### 4.3 Head forward (kept until backward)

- U-Net activations for all context views plus the refined Gaussians: +836 MiB at 6 views, +280 MiB at
  2 views, i.e. linear in `B x V`.

### 4.4 Rendering (kept until backward)

- Each target view is rasterized separately, and each call keeps its `geomBuffer`, `binningBuffer` and
  `imgBuffer` for backward (`save_for_backward` in `mask_diff_gaussian_rasterization/__init__.py:103`),
  so all target views' buffers coexist.
- `geomBuffer` ∝ number of Gaussians `P` (= `V x H x W`); `imgBuffer` ∝ pixels; `binningBuffer` ∝ tile
  pairs ∝ `P` x average screen footprint. Footprint ∝ (scale / distance to camera)², which the refine
  head's scale correction increases.
- The Gaussians are also copied once per target view (`repeat` in `render_masked`), ~64 MiB per view at 6 views.
- **The budget mask does not reduce this.** Masked-out Gaussians are still projected, binned and sorted;
  the mask only multiplies alpha when pixels are colored (`forward.cu:353` of the mask rasterizer).

### 4.5 Loss (kept until backward)

- LPIPS (VGG features saved for backward): +613 MiB kept, ~1 GB peak for 4 target views at 256x256,
  independent of the context view count. Linear in `B x target views x pixels`.

### 4.6 What does not change peak memory

| Factor | Why |
|---|---|
| Gradient accumulation | Each sample's activations are freed after its backward; only the head's gradients (~5 MiB) persist. Measured: 7,052,576,768 vs 7,052,576,256 bytes peak with and without accumulation 6. |
| Budget `k` | The mask rasterizer processes all Gaussians whatever `k` is (4.4). |
| Data loader workers | Host RAM only. |
| Validation | Runs under `inference_mode` (no saved tensors) on 2-view val10; not profiled here, and it never crashed. |

### 4.7 Allocator and precision

- PyTorch's caching allocator **reserves** more than it **allocates** (8.22 vs 7.05 GB in the batch-1
  smoke test); the gap is fragmentation. Jobs run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  (in `scripts/gpu_job.sh`), which reduces it.
- `16-mixed` runs the backbone and head in fp16, but the cost volume ends up fp32 (4.2) and everything
  after the encoder (mask, render, loss) runs in fp32 by design.

## 5. Headroom at 6 Views, Batch 1

| Phase | Normal step | Crash step |
|---|---|---|
| Encoder peak | 6.7 GB | (passed) |
| Render + loss phase | ≤ 2.8 GB | > 10.5 GB (8.5 GB held + 2.09 GiB request) |
| GPU limit | 10.57 GiB | 10.57 GiB |

The normal step has ~3.9 GB headroom. The crash needed ~8 GB more than normal in the render phase.

## 6. Levers

| Lever | Lowers | Effect on the crash case | Changes results? |
|---|---|---|---|
| 2 target views instead of 4 | render + LPIPS (4.4, 4.5) | ~2 x 2 GiB + base ≈ 6.5 GB: would likely have fit | yes, half the supervision per sample |
| Gradient checkpointing per target view | render + LPIPS: one view alive at a time | ~2 GiB + base: would likely have fit | no, ~10-20% slower |
| Limit the scale correction / screen radius | binning buffer (4.4) | addresses the size growth; unclear for the outlier (cause unknown) | yes, method change |
| Skip OOM batches, log the scene name | nothing | survives it, and identifies the scene | only the skipped batches |
| Cost volume in fp16, or `local_mv_match: 1` | encoder peak (4.2) | none (crash was in rendering); would allow batch 2 | yes, numerics of the frozen backbone (out of scope per project rules) |
| Gradient accumulation | nothing (4.6) | none | n/a |

Open question: what the crashing scene is. Logging the scene name on OOM, or a forward-only scan of the
train split for tile-pair outliers (~1 h at ~0.5 s/scene), would answer it.
