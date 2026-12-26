# Pose-free and pointmap-based feed-forward 3DGS models as DepthSplat alternatives, focused on how Gaussian centers are parameterized

Scope note: on 2026-12-14 I shallow-cloned the official repos and grepped the model code: NoPoSplat `a097a78`, Splatt3R `bda1dd0`, SelfSplat `1be9b01`, FreeSplatter `70ef1ff`, AnySplat `5f5e208`, YoNoSplat (HEAD), SPFSplat (HEAD), SpatialSplat (HEAD) and Depth-Anything-3 `3d835ec`. Line numbers refer to those snapshots, and links point to `main`, so lines may drift. Where a parameter count is "inferred from checkpoint size", it is file size divided by 4 bytes (fp32). It is unverified, because a Lightning `.ckpt` can also hold optimizer state.

Quick map: how each model's centers can move.

| Model | Center parameterization | Can a small head move centers freely in 3D? | Trained photometric-only? | GT poses usable at inference? |
|---|---|---|---|---|
| Splatt3R | MASt3R pointmap (detached) + learned unbounded 3D offset from the Gaussian DPT head | YES: the offset sits in the only trainable head | Yes (MSE + LPIPS, masked); MASt3R itself was 3D-supervised | No (pose-free, view-1 frame, metric scale) |
| NoPoSplat | Direct xyz pointmap from a separate "Gaussian center" DPT head | YES, if you unfreeze the center head (a DPT head, not tiny) | Yes (MSE + 0.05 LPIPS) | No in the released pose-free model (canonical view-1 frame) |
| SPFSplat / SpatialSplat | Same center head as NoPoSplat (NoPoSplat-derived code) | Same as NoPoSplat | SPFSplat: photometric + reprojection loss, no GT poses | No |
| YoNoSplat | Per-view local pointmap (x·z, y·z, z) from linear head on a 5-layer decoder, transformed by predicted OR GT c2w | YES: xy is not tied to the pixel ray | Not verified (scheduled GT-pose sampling, mix-forcing) | YES (GT extrinsics path exists) |
| FreeSplatter | Direct xyz in the reference camera frame from a linear unpatchify layer | YES, but the head is a single Linear layer | No: L_pos (GT-depth points) pre-training + L_align + render | No |
| AnySplat | VGGT depth head unprojected with predicted cameras, then voxelized; no offset | NO (Gaussian head has no position channel) | No: distillation from VGGT + geometry losses | Not in the released forward |
| Flash3D (mono) | Frozen UniDepth depth along the ray + learned 3D offset Δ | YES (Δ ∈ R³ from a ResNet U-Net) | Yes (L1 + SSIM) | Single view; combine views with GT poses yourself |
| SelfSplat | depth × ray + ±0.5 px xy offset (MVSplat style) | NO (same limit as DepthSplat) | Yes (self-supervised) | No |
| DA3-GS (Depth Anything 3) | depth × ray + xy offset (+ optional depth offset) | NO (along-ray only) | n/a | Pose-conditioned mode exists |
| InstantSplat | Per-scene optimization initialized from DUSt3R/MASt3R/VGGT points | n/a (not feed-forward) | n/a | n/a |

## 1. How are Gaussian means parameterized in each model, and is the position head separate from the attribute head?

### Takeaway
Only Splatt3R (pointmap + unbounded learned 3D offset, inside the trainable Gaussian head), NoPoSplat and its descendants SPFSplat and SpatialSplat (direct xyz pointmap from a separate center DPT head), YoNoSplat (free local xyz per view), FreeSplatter (direct xyz from a linear unpatchify layer) and the monocular Flash3D (depth + 3D offset Δ) let Gaussian centers move off the pixel ray. AnySplat, SelfSplat and DA3-GS keep centers on depth × ray, which is DepthSplat's limitation.

### Cited Findings
**Splatt3R**
- Paper: the Gaussian head predicts an offset Δ ∈ R³ per point, and the mean is μ = x + Δ, where x is MASt3R's pointmap. The head is a DPT running in parallel to MASt3R's point and matching heads, with exponential activations for scales and offsets — [Splatt3R arXiv 2408.13912, Sec. 3.3](https://arxiv.org/abs/2408.13912)
- Code: `gaussian_postprocess` splits the head output into `pts3d, conf, desc, desc_conf, offset, scales, rotations, sh, opacities` and sets `res['means'] = pts3d.detach() + offset` when `use_offsets`, otherwise `pts3d.detach()` — [catmlp_dpt_head.py L140-176](https://github.com/btsmart/splatt3r/blob/main/src/mast3r_src/mast3r/catmlp_dpt_head.py)
- The offset activation is `offsets = xyz/|xyz| * (exp(|xyz| - 6) - exp(-6))`. It is unbounded and near zero at init. The final-conv init uses std 0.001 and bias 0.001 for the 3 offset channels — [catmlp_dpt_head.py L100-107, L222-238](https://github.com/btsmart/splatt3r/blob/main/src/mast3r_src/mast3r/catmlp_dpt_head.py)
- The `.detach()` on `pts3d` means the 3D loss can move centers only through the offset channels, not through MASt3R's point head — [catmlp_dpt_head.py L174](https://github.com/btsmart/splatt3r/blob/main/src/mast3r_src/mast3r/catmlp_dpt_head.py)
- Ablation: removing offsets costs only about 0.1-0.4 dB PSNR on ScanNet++ — [Splatt3R Table 2](https://arxiv.org/abs/2408.13912). NoPoSplat's authors note that "these offsets are typically small and unable to resolve the misalignment problem" — [NoPoSplat appendix, Table 9 discussion](https://arxiv.org/abs/2410.24207)

**NoPoSplat**
- Paper: two DPT heads. The "Gaussian center head" uses only ViT-decoder features. The "Gaussian param head" also takes the RGB image (RGB shortcut). Centers are predicted directly in the canonical frame of view 1 — [NoPoSplat arXiv 2410.24207, Sec. 3.2-3.3](https://arxiv.org/abs/2410.24207)
- Code: `set_center_head(output_mode='pts3d', head_type='dpt', depth_mode=('exp', -inf, inf))` builds `downstream_head1/2`. `set_gs_params_head` builds separate `gaussian_param_head/2` (`dpt_gs`) with `out_nchan = raw_gs_dim` — [encoder_noposplat.py L82-104](https://github.com/cvg/NoPoSplat/blob/main/src/model/encoder/encoder_noposplat.py)
- In the pose-free path, `pts3d` goes straight in as `means`: `gaussians = self.gaussian_adapter.forward(pts_all.unsqueeze(-2), depths, ...)` — [encoder_noposplat.py L169-190](https://github.com/cvg/NoPoSplat/blob/main/src/model/encoder/encoder_noposplat.py). `UnifiedGaussianAdapter.forward(means, ...)` passes `means` through unchanged and only splits scales, rotations and SH from the raw params (scales = 0.001·softplus, clamp 0.3) — [gaussian_adapter.py L123-152](https://github.com/cvg/NoPoSplat/blob/main/src/model/encoder/common/gaussian_adapter.py)
- The param head receives the center head's `pts3d` as an input: `gaussian_param_head(dec1, res1['pts3d'].permute(0,3,1,2), view1['img'][:, :3], ...)` — [encoder_noposplat.py L164-166](https://github.com/cvg/NoPoSplat/blob/main/src/model/encoder/encoder_noposplat.py)
- The xyz activation is `reg_dense_depth(fmap[..., 0:3], mode=depth_mode)`. This is the DUSt3R "exp" norm-scaling of the xyz vector, unbounded — [postprocess.py L15-22](https://github.com/cvg/NoPoSplat/blob/main/src/model/encoder/heads/postprocess.py)
- The repo also has a non-pose-free branch, `GaussianAdapter`, that uses `means = origins + directions * depths` with `xy_ray` (depth along ray) — [gaussian_adapter.py L84-86](https://github.com/cvg/NoPoSplat/blob/main/src/model/encoder/common/gaussian_adapter.py)

**SPFSplat and SpatialSplat (NoPoSplat-derived)**
- Both call the same `set_center_head(output_mode='pts3d', head_type='dpt', ...)` — [SPFSplat encoder_spfsplat.py L95](https://github.com/ranrhuang/SPFSplat/blob/main/src/model/encoder/encoder_spfsplat.py); [SpatialSplat encoder_spatialsplat.py L96](https://github.com/shengyuuu/SpatialSplat/blob/main/src/model/encoder/encoder_spatialsplat.py)
- SpatialSplat feeds `res['pts3d']` into the Gaussian param head and an extra instance/semantic head — [encoder_spatialsplat.py L219-237](https://github.com/shengyuuu/SpatialSplat/blob/main/src/model/encoder/encoder_spatialsplat.py)

**YoNoSplat (ICLR 2026)**
- Code: a `point_decoder` (TransformerDecoder, dim 1024, 16 heads, default depth 5) feeds `point_head = LinearPts3d(..., output_dim=3)`. A separate `gaussian_decoder` (deepcopy) feeds `gaussian_head = LinearPts3d(..., output_dim=raw_gs_dim)`, and a separate camera decoder feeds `CameraHead` — [encoder_yonosplat.py L98-130](https://github.com/cvg/YoNoSplat/blob/main/src/model/encoder/encoder_yonosplat.py); [transformer_head.py L9-20](https://github.com/cvg/YoNoSplat/blob/main/src/model/encoder/layers/transformer_head.py)
- Local points: `xy, z = ret.split([2,1]); z = exp(z); local_points = cat([xy*z, z])`. The model regresses xy, so a point is not tied to its pixel ray — [encoder_yonosplat.py L212-215](https://github.com/cvg/YoNoSplat/blob/main/src/model/encoder/encoder_yonosplat.py)
- World means: `means = einsum(extrinsics, homogenize_points(means))[..., :3]` with c2w either predicted, GT (`context['extrinsics']`), or scheduled-sampled during training (`gt_pose_final_sample_ratio: 0.9`) — [encoder_yonosplat.py L251-275](https://github.com/cvg/YoNoSplat/blob/main/src/model/encoder/encoder_yonosplat.py); [gaussian_adapter.py L150-154](https://github.com/cvg/YoNoSplat/blob/main/src/model/encoder/common/gaussian_adapter.py)
- Paper summary: the model predicts local Gaussians and camera poses per view and aggregates them with either predicted or provided poses. It also predicts intrinsics and uses a "mix-forcing" training strategy — [YoNoSplat arXiv 2511.07321](https://arxiv.org/html/2511.07321v1); [MSR page](https://www.microsoft.com/en-us/research/?p=1162100)

**FreeSplatter**
- Paper: the last transformer tokens go through one linear layer to p²·q values (p=8), unpatchified into "Gaussian maps". "We directly predict Gaussian locations in the reference frame", and an L_align loss keeps them on camera rays — [FreeSplatter arXiv 2412.09573, Sec. 3.2-3.3](https://arxiv.org/abs/2412.09573)
- Code: `self.unpatchify = nn.Linear(inner_dim, patch_size**2 * output_dim)` — [transformer.py ~L107](https://github.com/TencentARC/FreeSplatter/blob/main/freesplatter/models/transformer.py). The renderer splits `xyz, features, opacity, scaling, rotation = latent.split([3, shs_dim, 1, 3, 4])` — [renderer/gaussian_renderer.py L33](https://github.com/TencentARC/FreeSplatter/blob/main/freesplatter/models/renderer/gaussian_renderer.py)

**AnySplat**
- Paper: a depth DPT head (VGGT-initialized) predicts depth, which is "back-projected through the predicted camera poses to yield each Gaussian's center". A separate Gaussian head predicts opacity, rotation, scale, SH and a voxel confidence, with no position term. A differentiable voxelization then merges centers by confidence-softmax — [AnySplat arXiv 2505.23716, Sec. 3, Eq. 4-7](https://arxiv.org/abs/2505.23716)
- Code: `pts_all = batchify_unproject_depth_map_to_point_map(depth_map, extrinsic, intrinsic)` (or `point_head` if `pred_head_type == "point"`), then `voxelizaton_with_fusion`. The `UnifiedGaussianAdapter` passes `means` through — [anysplat.py L403-533](https://github.com/InternRobotics/AnySplat/blob/main/src/model/encoder/anysplat.py); [gaussian_adapter.py L112-139](https://github.com/InternRobotics/AnySplat/blob/main/src/model/encoder/common/gaussian_adapter.py)

**Flash3D (monocular)**
- μ = (u_x·d/f, u_y·d/f, d) + Δ, with d from frozen UniDepth (plus non-negative depth offsets δ_i for extra layers, K=2) and Δ ∈ R³ predicted per Gaussian by a ResNet-50 U-Net — [Flash3D arXiv 2406.04343, Sec. 3.1-3.2](https://arxiv.org/abs/2406.04343)

**SelfSplat**
- Code: `depths = 1/disps`, `offset_xy = gaussians[..., :2].sigmoid()`, `xy_ray += (offset_xy - 0.5) * pixel_size`, then `means = origins + directions * depths` — [encoder_self.py L279-295](https://github.com/Gynjn/selfsplat/blob/main/src/model/encoder/encoder_self.py); [gaussian_adapter.py L133](https://github.com/Gynjn/selfsplat/blob/main/src/model/encoder/common/gaussian_adapter.py)

**Depth Anything 3 (GS head)**
- `gs_adapter.py`: optional `pred_offset_depth` (default False) adds a depth residual, `pred_offset_xy` (default True) shifts `xy_ray` by `offset_xy * pixel_size`, and `gs_means_world = origins + directions * gs_depths` — [DA3 gs_adapter.py L33-117](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/src/depth_anything_3/model/gs_adapter.py)

**PreF3R**
- Builds on DUSt3R with a spatial memory network (Spann3R-style) for variable-length sequences and adds a Gaussian head. It is supervised with photometric + pointmap regression loss — [PreF3R arXiv 2411.16877](https://arxiv.org/abs/2411.16877v1); [project page](https://computationalrobotics.seas.harvard.edu/PreF3R)

### Inferences
- "Pointmap + offset" (Splatt3R, Flash3D) is structurally closest to what we want. The base geometry stays frozen, and a small head owns a free 3D residual, so a 3D loss (Chamfer vs. GT 3DGS) has a direct gradient path to center positions.
- "Direct xyz head" (NoPoSplat, SPFSplat, SpatialSplat, FreeSplatter, YoNoSplat) also moves centers freely. Then the head being fine-tuned *is* the geometry head, so training it touches all geometry, not a residual. With NoPoSplat you can unfreeze `downstream_head1/2` (center DPT) and/or `gaussian_param_head/2` while freezing the ViT.
- In NoPoSplat the param head consumes `pts3d`. Fine-tuning the center head therefore also shifts the param head's input distribution, which is a coupling to watch.

### Gaps
- PreF3R: I could not locate the official repo (a `ZequnZ/PreF3R` guess failed), so the center parameterization in code is unverified. The abstract implies a DUSt3R-style pointmap.
- FLARE (CVPR 2025), PF3plat (ICML 2025), VicaSplat, Uni3R, WorldMirror (HunyuanWorld-Mirror), SPFSplatV2, DeltaSplat (arXiv 2610.09853) and SG-Splat (arXiv 2610.35361) surfaced in searches but were not read. Their center parameterization is unverified.
- Gen3DSR (compositional single-image scene reconstruction) was not checked. It is probably not a feed-forward multi-view 3DGS model.

## 2. Is there a separate lightweight output head that can be fine-tuned alone (backbone frozen)? Head size vs. whole model

### Takeaway
Splatt3R was designed exactly as "frozen backbone + trainable Gaussian DPT head". NoPoSplat, SPFSplat and SpatialSplat have cleanly separated DPT center and param heads. YoNoSplat has per-task decoder + linear-head pairs with a `set_freeze` API. FreeSplatter's only head is a single Linear layer. No source gives exact head parameter counts. DPT heads on a ViT-L/B MASt3R backbone are typically on the order of tens of millions of params (unverified), so far from tiny.

### Cited Findings
- Splatt3R freezes everything except the Gaussian DPT: `self.encoder.requires_grad_(False)`, `downstream_head1.gaussian_dpt.dpt.requires_grad_(True)`, same for head 2. Only with `mast3r_loss_weight` set are the full downstream heads unfrozen — [main.py L61-63, L79-82](https://github.com/btsmart/splatt3r/blob/main/main.py). The encoder forward runs under `torch.no_grad()` — [main.py ~L86-90](https://github.com/btsmart/splatt3r/blob/main/main.py)
- Paper: "During training, we only train the Gaussian prediction head, relying on a pre-trained MASt3R model for the other parameters" — [Splatt3R Sec. 3.3](https://arxiv.org/abs/2408.13912)
- NoPoSplat: encoder ViT-L (patch 16), decoder ViT-B. The encoder, decoder and center head are initialized from MASt3R, and the rest (param head) randomly — [NoPoSplat Sec. 4 implementation details](https://arxiv.org/abs/2410.24207). Heads are separate modules: `downstream_head1/2` (center) and `gaussian_param_head/2` (params) — [encoder_noposplat.py L82-104](https://github.com/cvg/NoPoSplat/blob/main/src/model/encoder/encoder_noposplat.py)
- YoNoSplat `set_freeze` groups include `"heads": [point_decoder, point_head, gaussian_decoder, gaussian_head, rgb_embed]` and `'encoder+decoder+point_head'` — [encoder_yonosplat.py L137-150](https://github.com/cvg/YoNoSplat/blob/main/src/model/encoder/encoder_yonosplat.py). `point_decoder` is a 5-layer, 1024-dim transformer (default `depth=5`) — [transformer_head.py L9-20](https://github.com/cvg/YoNoSplat/blob/main/src/model/encoder/layers/transformer_head.py)
- FreeSplatter: 306M params total. The output head is `nn.Linear(1024, 8²·23)` — [README model table](https://github.com/TencentARC/FreeSplatter/blob/main/README.md); [configs/freesplatter-scene.yaml](https://github.com/TencentARC/FreeSplatter/blob/main/configs/freesplatter-scene.yaml)
- AnySplat: about 886M params total. It reports ablations freezing "all transformer layers" (17.84 dB) and "AA transformer layers" (17.90 dB) vs. full (18.25 dB) on Hypersim — [AnySplat Sec. 4.1, Table 5](https://arxiv.org/abs/2505.23716)
- Flash3D: UniDepth frozen. The trainable part is a ResNet-50 encoder + U-Net decoders (depth-offset and Gaussian decoders) — [Flash3D Sec. 4.1, App. 8.1](https://arxiv.org/abs/2406.04343)

### Inferences
- A Linear(1024 → 1472) head is about 1.5M params (computed from the config). YoNoSplat's 5-layer 1024-dim decoder is about 60M (12·d² per block, an estimate). A MASt3R-style DPT head is probably 10-30M (estimate, not measured). Our DepthSplat `gaussian_head` comparison point should be measured locally.
- For a clean A/B (photometric vs. photometric + 3D), Splatt3R's split (frozen pointmap, trainable offset + attribute head) matches our DepthSplat setup most closely, with the along-ray restriction removed.
- Exact head param counts can be obtained by instantiating the models locally (`sum(p.numel())` per submodule). I did not run third-party code.

### Gaps
- No primary source gives per-head parameter counts for NoPoSplat, Splatt3R or YoNoSplat.

## 3. Total params, views, resolution, training data, and losses (photometric only?)

### Takeaway
NoPoSplat and Splatt3R heads were trained photometric-only. Splatt3R inherits geometry from 3D-supervised MASt3R and needs metric GT depth for its loss mask. FreeSplatter (L_pos with GT points + L_align), AnySplat (VGGT distillation) and PreF3R (pointmap loss) used 3D or pseudo-3D supervision. Only NoPoSplat, SPFSplat and YoNoSplat have RE10K and DL3DV checkpoints.

### Cited Findings
- **NoPoSplat**: MSE + LPIPS (weights 1, 0.05), trained only on target RGB. 256×256 for all benchmarks, plus a 512×512 model fine-tuned from it on RE10K+DL3DV. 2 views (3-view ablation). RE10K, ACID, and RE10K+DL3DV. 8×GH200, batch 128, about 6 h for 256² — [NoPoSplat Sec. 3.5, Sec. 4, App. A](https://arxiv.org/abs/2410.24207). It can also be trained without MASt3R init with similar performance (appendix claim) — [same](https://arxiv.org/abs/2410.24207)
- NoPoSplat checkpoints: `re10k`, `acid`, `mixRe10kDl3dv`, `mixRe10kDl3dv_512x512`, `re10k_3views`, each 2448 MB — [HF botaoye/NoPoSplat](https://huggingface.co/botaoye/NoPoSplat). If fp32 weights-only, that is about 610M params (inferred, unverified).
- **Splatt3R**: ScanNet++ only, 512×512, 2 views, about 500k iterations (2000 "epochs"). MSE + 0.25 LPIPS with a covisibility loss mask built from GT depth. Adam, lr 1e-5. Constant colour (SH degree 1 config; SH-4 hurt) — [Splatt3R Sec. 4.1, Table 2](https://arxiv.org/abs/2408.13912); [configs/main.yaml](https://github.com/btsmart/splatt3r/blob/main/configs/main.yaml). Backbone: MASt3R ViT-L encoder (24×1024) + ViT-B decoder (12×768) — [main.py L43-59](https://github.com/btsmart/splatt3r/blob/main/main.py). Checkpoint 3231 MB — [HF brandonsmart/splatt3r_v1.0](https://huggingface.co/brandonsmart/splatt3r_v1.0) (about 800M params if fp32, inferred).
- **Splatt3R retrain caveat**: NoPoSplat's authors could not retrain Splatt3R on RE10K with the official code because it "can only be trained on datasets with metric pose ground truth". A modified retrain reached 19.35 dB vs. NoPoSplat's 25.03 dB on RE10K — [NoPoSplat App., Table 9](https://arxiv.org/abs/2410.24207)
- **SPFSplat (ICCV 2025)**: no GT poses in training or inference. The pose head is supervised via rendering, plus a reprojection loss — [arXiv 2508.01171](https://arxiv.org/html/2508.01171v2); [ICCV poster](https://iccv.thecvf.com/virtual/2025/poster/2493). Repo has a `loss_reproj.py` and a `loss_point.py` — [SPFSplat src/loss](https://github.com/ranrhuang/SPFSplat/tree/main/src/loss). Checkpoints: `acid`, `re10k`, `re10k_10view`, `re10k_dl3dv`, `re10k_nointrin` (7356 MB each, probably with optimizer state) — [HF RanranHuang/SPFSplat](https://huggingface.co/RanranHuang/SPFSplat)
- **YoNoSplat**: checkpoints `re10k_224x224_ctx2to32`, `dl3dv_224x224_ctx2to32`, `re10k_518x280_ctx2to32`, `dl3dv_518x280_ctx2to32` (3860 MB each) — [HF botaoye/YoNoSplat](https://huggingface.co/botaoye/YoNoSplat); [README](https://github.com/cvg/YoNoSplat/blob/main/README.md). Training is initialized from Pi3 (3835 MB safetensors) — [README L111](https://github.com/cvg/YoNoSplat/blob/main/README.md); [HF yyfz233/Pi3](https://huggingface.co/yyfz233/Pi3). That suggests roughly 1B params (inferred). 2 to 32 context views. Reconstructs 100 views at 280×518 in 2.69 s on a GH200 — [arXiv 2511.07321](https://arxiv.org/html/2511.07321v1)
- **FreeSplatter-S**: trained on BlendedMVS, ScanNet++ and CO3Dv2 at 512×512. Loss = render (MSE + LPIPS) + 1.0·L_align + 10·L_pos for the first 100k steps; L_pos supervises positions with GT depth-unprojected points. Without L_align, ScanNet++ PSNR drops from 25.8 to 21.3 dB — [FreeSplatter Sec. 3.3, 4.1, Table 6](https://arxiv.org/abs/2412.09573). 306M params — [README](https://github.com/TencentARC/FreeSplatter/blob/main/README.md)
- **AnySplat**: about 886M params, VGGT-initialized. Trained on 9 datasets including DL3DV, ScanNet++, ARKitScenes, Hypersim, BlendedMVS and CO3D (RE10K excluded). 2-24 views, long side ≤448. 16×A800 for about 2 days with bf16, FlashAttention and gradient checkpointing. RGB loss + geometry consistency + pose/depth distillation from frozen VGGT. Without distillation, PSNR collapses to 7.28 dB — [AnySplat Sec. 4.1, Table 5](https://arxiv.org/abs/2505.23716). Weights 2945 MB — [HF lhjiang/anysplat](https://huggingface.co/lhjiang/anysplat)
- **Flash3D**: RE10K only, single view. L1 + 0.85·SSIM, no depth supervision. 40k steps, batch 16, one A6000 in about 16-24 h — [Flash3D Sec. 4.1, App. 8.2](https://arxiv.org/abs/2406.04343)
- **DA3**: the GS head exists only for DA3-Giant (1.15B) and the Nested Giant-Large (1.40B). Large is 0.35B, Base 0.12B, Small 0.08B, all without GS — [DA3 README model table](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/README.md)
- **PreF3R**: photometric + pointmap regression loss. Trained on high-overlap sequences, 20 FPS on an H100 — [arXiv 2411.16877](https://arxiv.org/abs/2411.16877v1)

### Inferences
- Within the 20-400M budget, only FreeSplatter (306M) fits by verified count. NoPoSplat (about 610M by checkpoint), Splatt3R (about 800M), AnySplat (886M) and YoNoSplat (about 1B) exceed it. Since the backbone stays frozen and no gradients flow through it, the parameter count mostly affects forward memory, not trainability.
- If "originally trained photometric-only" matters, the cleanest candidates are NoPoSplat (whole model, photometric only) and Splatt3R's Gaussian head (photometric only, though on 3D-supervised MASt3R).

### Gaps
- Exact parameter counts for NoPoSplat, Splatt3R and YoNoSplat are not stated in their papers. The counts above come from checkpoint sizes and are unverified.
- YoNoSplat's loss composition (photometric only, or with pose/point terms) was not verified from the paper.

## 4. Public code and pretrained checkpoints; dataset coverage (DL3DV, RE10K)

### Takeaway
Every main candidate has public inference code and weights. For DL3DV, use NoPoSplat `mixRe10kDl3dv(_512x512)`, SPFSplat `re10k_dl3dv`, YoNoSplat `dl3dv_*`, or AnySplat (DL3DV in its training mix). Splatt3R (ScanNet++ only) and FreeSplatter (no training code) are weaker fits for our data.

### Cited Findings
- NoPoSplat: code plus RE10K, ACID, RE10K+DL3DV (256 and 512) and 3-view checkpoints — [GitHub cvg/NoPoSplat](https://github.com/cvg/NoPoSplat); [HF](https://huggingface.co/botaoye/NoPoSplat)
- Splatt3R: code and training code (PyTorch Lightning, ScanNet++ loader), ScanNet++ checkpoint only — [GitHub btsmart/splatt3r](https://github.com/btsmart/splatt3r); [HF](https://huggingface.co/brandonsmart/splatt3r_v1.0)
- YoNoSplat: code plus RE10K and DL3DV at 224² and 518×280 (the README still lists "Release high-resolution models" as a TODO, but the 518×280 files are on HF) — [GitHub cvg/YoNoSplat](https://github.com/cvg/YoNoSplat); [HF](https://huggingface.co/botaoye/YoNoSplat)
- SPFSplat: code plus ACID, RE10K, RE10K-10view, RE10K+DL3DV and no-intrinsics checkpoints — [GitHub ranrhuang/SPFSplat](https://github.com/ranrhuang/SPFSplat); [HF](https://huggingface.co/RanranHuang/SPFSplat)
- SpatialSplat: repo exists with the encoder code. Checkpoint availability was not checked — [GitHub shengyuuu/SpatialSplat](https://github.com/shengyuuu/SpatialSplat)
- FreeSplatter: inference code and Gradio app plus O, O-2dgs and S (scene) weights. The README documents no training code — [GitHub TencentARC/FreeSplatter](https://github.com/TencentARC/FreeSplatter)
- AnySplat: code plus a single model — [GitHub InternRobotics/AnySplat](https://github.com/InternRobotics/AnySplat); [HF lhjiang/anysplat](https://huggingface.co/lhjiang/anysplat)
- Flash3D: code and models via the project page — [Flash3D project](https://www.robots.ox.ac.uk/~vgg/research/flash3d/)
- DA3: code plus GS-capable Giant models under CC BY-NC 4.0 — [GitHub ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3)

### Inferences
- If we need DL3DV coverage plus a ready training pipeline (Lightning/Hydra, pixelSplat-style like DepthSplat), NoPoSplat, SPFSplat and YoNoSplat share the DepthSplat/MVSplat codebase lineage (`src/model/encoder/...`, `GaussianAdapter`, Hydra configs). That should make porting our head-only overfit harness cheapest.

### Gaps
- PreF3R code and checkpoint availability: not found.

## 5. GPU memory and feasibility on an 11 GB RTX 2080 Ti (sm_75, no bf16); resolution constraints

### Takeaway
Splatt3R is the only model with a documented 2080 Ti data point: about 4 FPS inference at 512×512. NoPoSplat's 256² checkpoints are trained square, but the code includes a landscape transpose wrapper. YoNoSplat (224² or 518×280, patch 14) and AnySplat (patch 14, ≤448 long side) need 14-divisible sizes. AnySplat hardcodes bf16 autocast, which the 2080 Ti cannot run natively.

### Cited Findings
- Splatt3R: "our method can reconstruct scenes at ~4 FPS on an RTX2080ti at 512x512 resolution" (0.268 s encoding) — [Splatt3R Sec. 4.2, Table 3](https://arxiv.org/abs/2408.13912)
- Splatt3R: without loss masking, "the size of the Gaussians grows in an unbounded manner, until the memory cost of rendering the Gaussians causes training to halt" — [Splatt3R Sec. 4.3](https://arxiv.org/abs/2408.13912)
- NoPoSplat: 256×256 and 512×512 models. `transpose_to_landscape(..., activate=landscape_only)` wraps the heads — [NoPoSplat Sec. 4](https://arxiv.org/abs/2410.24207); [encoder_noposplat.py L91-93](https://github.com/cvg/NoPoSplat/blob/main/src/model/encoder/encoder_noposplat.py)
- AnySplat: the aggregator runs under `torch.amp.autocast("cuda", dtype=torch.bfloat16)` with `image.to(torch.bfloat16)` — [anysplat.py ~L403-408](https://github.com/InternRobotics/AnySplat/blob/main/src/model/encoder/anysplat.py). Training used bf16, FlashAttention and gradient checkpointing on A800s — [AnySplat Sec. 4.1](https://arxiv.org/abs/2505.23716)
- YoNoSplat: `use_checkpoint: true` (gradient checkpointing) is the default in `config/model/encoder/yonosplat.yaml`. Its decoders run under autocast and its heads in fp32 (`autocast(enabled=False)`) — [encoder_yonosplat.py L208-215](https://github.com/cvg/YoNoSplat/blob/main/src/model/encoder/encoder_yonosplat.py)
- FreeSplatter: patch 8, 24 layers × 1024 dim on 512² inputs means 4096 tokens per view. It uses xformers memory-efficient attention — [config](https://github.com/TencentARC/FreeSplatter/blob/main/configs/freesplatter-scene.yaml); [transformer.py L47](https://github.com/TencentARC/FreeSplatter/blob/main/freesplatter/models/transformer.py)

### Inferences
- For head-only fine-tuning, the frozen backbone can run in fp16 under `no_grad`. Memory is then dominated by the head activations, rendering and LPIPS. Our A1/A2 numbers (about 5.4-9.8 GB for DepthSplat) suggest 2-6 views at about 256×448 are feasible for NoPoSplat and Splatt3R. The ViT-L forward at 512² already fits a 2080 Ti per Splatt3R's timing. This is inferred, not measured.
- 256×448: NoPoSplat and Splatt3R (patch 16) accept 256×448 shape-wise, but the released weights were trained on square crops (NoPoSplat 256² or 512², Splatt3R 512²). Expect some degradation. YoNoSplat and AnySplat (patch 14) would need 252×448 or 266×448, or their 518×280 setting.
- AnySplat on sm_75 would need the bf16 autocast changed to fp16, which is an untested numerical risk. YoNoSplat's ~1B backbone weights alone are about 2 GB in fp16, still workable for a frozen forward.
- MASt3R/DUSt3R-based models (Splatt3R, NoPoSplat) are natively two-view (cross-attention between pairs). NoPoSplat extends to 3 views by concatenating the other views' tokens. For 4-6 views, YoNoSplat (2-32), AnySplat (2-24+) and FreeSplatter (N views) are the natural choices.

### Gaps
- No measured peak-memory numbers for fine-tuning any of these models on an 11 GB card were found.

## 6. Poses at inference, whether GT poses can be supplied, and output frame and alignment to the GT world frame

### Takeaway
Most pose-free models output Gaussians in view 1's camera frame at a model-chosen scale (metric for Splatt3R and MASt3R, learned dataset scale for NoPoSplat). A 3D loss against a GT 3DGS in DL3DV world coordinates therefore needs a Sim(3) alignment: c2w of view 1 plus a scale factor. YoNoSplat is the exception: it can take GT extrinsics directly and outputs in the GT world frame, provided the scale convention matches.

### Cited Findings
- NoPoSplat: "we anchor the first input view as the global reference coordinate system". Intrinsics are injected as a token to resolve scale. Evaluation optimizes target poses photometrically ("Evaluation-Time Pose Alignment") — [NoPoSplat Sec. 3.3-3.5](https://arxiv.org/abs/2410.24207)
- Splatt3R: predictions live in "the first image's camera frame" and "our model is reconstructing the scene in metric scale" (from MASt3R). Retraining on RE10K required rescaling the COLMAP target poses to the MASt3R point-cloud scale and using MASt3R's estimated intrinsics, because GT intrinsics caused failure — [Splatt3R Sec. 3.3, 4.2](https://arxiv.org/abs/2408.13912); [NoPoSplat App., Splatt3R retrain](https://arxiv.org/abs/2410.24207)
- FreeSplatter: Gaussians are in the reference (first) view's camera frame. Poses and focal length are recovered after the fact via PnP-RANSAC, and evaluation aligns cameras to target viewpoints — [FreeSplatter Sec. 3.2, 4.2](https://arxiv.org/abs/2412.09573)
- AnySplat: the first camera is the identity. Evaluation aligns rotations to the first camera and scales translations by a median-distance ratio — [AnySplat Sec. 3, 4.1](https://arxiv.org/abs/2505.23716). The cameras come from its own camera head (`pose_encoding_to_extri_intri`) — [anysplat.py ~L410-415](https://github.com/InternRobotics/AnySplat/blob/main/src/model/encoder/anysplat.py)
- YoNoSplat: `c2w = context['extrinsics']` when `pose_free` is False, or with scheduled probability during training. Predicted poses are re-expressed relative to view 1 (`w2c_v1 @ camera_poses`) — [encoder_yonosplat.py L227-230, L251-266](https://github.com/cvg/YoNoSplat/blob/main/src/model/encoder/encoder_yonosplat.py)
- DA3 GS adapter: when predicted and GT extrinsics differ, it estimates a Umeyama scale between them (clamped to [1/3, 3]) and rescales camera translations — [gs_adapter.py L87-100](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/src/depth_anything_3/model/gs_adapter.py)
- Flash3D: COLMAP poses are arbitrary-scale. Novel-view evaluation aligns scale to the network's metric depth with RANSAC — [Flash3D App. 8.3](https://arxiv.org/abs/2406.04343)

### Inferences
- For our photometric-vs-photometric+3D experiment, the frame mapping per model is:
  - NoPoSplat, SPFSplat, SpatialSplat, Splatt3R, FreeSplatter: transform outputs with the GT c2w of context view 1, then fit one scale s, for example by median depth ratio or Umeyama between the predicted view-1 pointmap and GT depth/3DGS. Either freeze s, computed once from the frozen model, or make it part of the loss. Otherwise the Chamfer loss will mostly learn a global rescale. Rendering targets for the photometric loss also need the GT target poses rescaled by 1/s (what NoPoSplat did when retraining Splatt3R).
  - YoNoSplat: pass GT extrinsics (`pose_free=False`, or GT c2w at inference). Local points are then mapped by GT poses into the GT world frame. The local-point scale must still match the dataset's pose normalization, which needs checking in its dataset or shim code.
- Because DL3DV and SceneSplat GT 3DGS live in COLMAP's arbitrary scale, a metric model (Splatt3R/MASt3R) always needs a scale fit. A model trained on DL3DV with its normalization (NoPoSplat mix, SPFSplat `re10k_dl3dv`, YoNoSplat dl3dv) may be closer, but still requires view-1 alignment.

### Gaps
- How NoPoSplat and YoNoSplat normalize GT pose scale in their dataloaders (for example unit baseline between context views) was not verified. It determines whether a fixed scale factor is enough.

## 7. Suitability verdict for a head-only photometric vs. photometric+3D-loss overfit

### Takeaway
Ranked by fit for "small trainable head that can move centers freely, frozen backbone, photometric-origin, 11 GB, DL3DV/RE10K":

1. **Splatt3R**: best structural match. The trainable Gaussian DPT head already owns an unbounded 3D offset on top of frozen, detached MASt3R points. Main costs: 2 views, 512² ScanNet++ weights, metric scale needing a Sim(3) fit, no DL3DV checkpoint.
2. **NoPoSplat (or SPFSplat `re10k_dl3dv`)**: fine-tune the center DPT head (direct xyz) with ViT frozen, optionally plus the param head. It has DL3DV-mixed weights and a DepthSplat-like codebase. The "head" is a full DPT, and it is 2 or 3 views only.
3. **YoNoSplat**: the only one that natively takes GT poses and has DL3DV weights and 2-32 views. The trainable unit would be `point_decoder + point_head` (about 60M, estimated). The backbone is about 1B (Pi3), larger than the target size range.
4. **Flash3D**: monocular, but its μ = unproject(d) + Δ is exactly "frozen depth + free 3D offset head". It is cheap to train on one GPU and RE10K-trained. Multi-view would mean per-view prediction merged with GT poses.
5. **FreeSplatter**: xyz is free, but the head is one Linear layer, there is no training code, and pre-training was 3D-supervised (L_pos).
6. Not suitable: AnySplat (centers = depth × ray from the VGGT depth head, no offset, bf16, distillation-trained), SelfSplat and DA3-GS (along-ray like DepthSplat), and InstantSplat (per-scene optimization, not feed-forward).

### Cited Findings
- Splatt3R head-only training, frozen MASt3R, offset channels in the trainable head — [main.py L61-63](https://github.com/btsmart/splatt3r/blob/main/main.py); [catmlp_dpt_head.py L150-176](https://github.com/btsmart/splatt3r/blob/main/src/mast3r_src/mast3r/catmlp_dpt_head.py)
- NoPoSplat photometric-only, separate center head — [NoPoSplat Sec. 3.2, 3.5](https://arxiv.org/abs/2410.24207); [encoder_noposplat.py L82-104](https://github.com/cvg/NoPoSplat/blob/main/src/model/encoder/encoder_noposplat.py)
- YoNoSplat GT-pose path and free local xyz — [encoder_yonosplat.py L212-275](https://github.com/cvg/YoNoSplat/blob/main/src/model/encoder/encoder_yonosplat.py)
- Flash3D's 3D offset formulation — [Flash3D Sec. 3.1-3.2](https://arxiv.org/abs/2406.04343)
- AnySplat centers from depth unprojection — [AnySplat Eq. 4](https://arxiv.org/abs/2505.23716)
- InstantSplat initializes Gaussians from DUSt3R point clouds and then optimizes per scene — [FreeSplatter related work describing InstantSplat](https://arxiv.org/abs/2412.09573)

### Inferences
- Splatt3R's `.detach()` on `pts3d` is useful for our A/B: the 3D loss can only act through the offset, so any 3D gain is attributable to the head. Its offset ablation (only about 0.1-0.4 dB) also suggests that photometric-only training barely uses the offsets. That makes it a good testbed for whether a 3D loss makes the offsets matter.
- A risk shared by all direct-xyz models: with a 3D loss on a single overfit scene, the head can move Gaussians toward GT 3DGS centers while hurting rendering. Report both PSNR/LPIPS and Chamfer at the same Gaussian count, consistent with the project's budget rules.
- DepthSplat-native alternative (no new model): add a 3D-offset channel to our own refine head, as in Flash3D or Splatt3R (`μ = ray·depth + Δ` with an exp-activated Δ initialized near zero). This tests the same hypothesis with no frame or scale alignment issues. It requires deviating from "±0.5 px ray shift only" but keeps DepthSplat frozen.

### Gaps
- No paper in this set reports head-only fine-tuning with an added 3D loss against a GT 3DGS, so there is no prior evidence on the expected effect size.
- Unverified candidates that could change the ranking: FLARE, PF3plat, SPFSplatV2, DeltaSplat (2610.09853, which claims +1.75 dB over YoNoSplat on DL3DV per its own abstract), SG-Splat (2610.35361), WorldMirror, Uni3R.
