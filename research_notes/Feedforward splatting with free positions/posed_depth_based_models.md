# Posed, depth/cost-volume based feed-forward 3DGS models: how Gaussian centers are parameterized (alternatives to DepthSplat for a head-only photometric vs photometric+3D-loss overfit)

Scope note: the code line numbers come from shallow clones of each repo's `main` branch, made 2026-12-14. Short commit hashes appear in each link. Each paper claim cites arXiv. "Inferred" marks my own reading of code or arithmetic that no source states. Reference point: in DepthSplat, `means = origin + dir * depth`. `depth` comes from the (frozen) depth network. `gaussian_head` only adds a sigmoid xy offset of ±0.5 px. A grep of `cvg/depthsplat@2dad25a7b9` finds no `to_disparity`/`delta_disps` residual-depth head, unlike the MVSplat family below.

## Q1. How are Gaussian means parameterized, and where does depth come from (separate/freezable depth net vs same head)?

### Takeaway
Almost all posed pixel-aligned models (pixelSplat, MVSplat, MVSplat360, TranSplat, HiSplat, GGN, ZPressor, FreeSplat, eFreeSplat) use `origin + dir * depth` with a lateral offset of at most ±0.5 px, or none. They differ in WHO produces depth. The MVSplat family has a tiny separate conv head (`to_disparity`) that adds an unbounded residual disparity (clamped only to [1/far, 1/near]). A small trainable head CAN therefore move centers along the ray, which DepthSplat's `gaussian_head` cannot. Only three models move centers freely in 3D from a trainable head: ReSplat (unbounded additive 3D `delta_means` from a recurrent update head on a frozen initializer), VolSplat (sigmoid-bounded 3D offset of ±1.5 voxel around a voxel centroid) and Generative Densification (3D offsets for densified Gaussians, but scene-level code not released).

### Cited Findings
**pixelSplat (CVPR 2024, arXiv 2312.12337)**
- Depth is sampled from a per-pixel discrete distribution. A single `ReLU + Linear(d_in, 2*num_samples*num_surfaces)` projection outputs a depth-bucket pdf (softmax) plus a sigmoid intra-bucket offset. `relative_disparity = (index + offset)/s` is then converted to depth between near and far. Opacity comes from the pdf. — [depth_predictor_monocular.py](https://github.com/dcharatan/pixelsplat/blob/59d420a409/src/model/encoder/epipolar/depth_predictor_monocular.py)
- The xy offset is `offset_xy = gaussians[..., :2].sigmoid(); xy_ray = xy_ray + (offset_xy - 0.5) * pixel_size`, and `means = origins + directions * depths[..., None]`. — [encoder_epipolar.py L161-163](https://github.com/dcharatan/pixelsplat/blob/59d420a409/src/model/encoder/encoder_epipolar.py#L161-L163), [gaussian_adapter.py L84](https://github.com/dcharatan/pixelsplat/blob/59d420a409/src/model/encoder/common/gaussian_adapter.py#L84)
- pixelSplat "predicts a probabilistic depth distribution for each input view and then samples depths from that predicted distribution". Good geometry needs extra depth-regularized fine-tuning (50k steps). — [MVSplat paper, arXiv 2403.14627](https://arxiv.org/abs/2403.14627)

**MVSplat (ECCV 2024, arXiv 2403.14627)**
- Depth comes from a plane-sweep cost volume, a U-Net and a softmax-weighted coarse disparity. A "very lightweight 2D U-Net" then "outputs per-view residual depths" that are added to the coarse depth. Centers are the unprojected depths. Training is "purely with the photometric loss" (MSE ×1 + LPIPS ×0.05). — [arXiv 2403.14627](https://arxiv.org/abs/2403.14627)
- Code: `to_gaussians` (Conv3x3→GELU→Conv3x3) predicts covariance/color and the 2 xy-offset channels. A SEPARATE `to_disparity` (Conv3x3 64→128, GELU, Conv3x3 128→2) predicts `delta_disps` and opacity: `fine_disps = (fullres_disps + delta_disps).clamp(1/far, 1/near); depths = 1/fine_disps`. — [depth_predictor_multiview.py L244-260, L349-357, L392-398](https://github.com/donydchen/mvsplat/blob/01f9a28edb/src/model/encoder/costvolume/depth_predictor_multiview.py#L244-L260)
- The xy offset is the same sigmoid ±0.5 px. — [encoder_costvolume.py L198-200](https://github.com/donydchen/mvsplat/blob/01f9a28edb/src/model/encoder/encoder_costvolume.py#L198-L200); means at [gaussian_adapter.py L85](https://github.com/donydchen/mvsplat/blob/01f9a28edb/src/model/encoder/common/gaussian_adapter.py#L85)

**MVSplat360 (NeurIPS 2024, arXiv 2411.04924)**
- MVSplat360 uses the identical MVSplat geometry path: `to_disparity` with `fine_disps = (fullres_disps + delta_disps).clamp(...)` and a sigmoid ±0.5 px xy offset. A video diffusion model (SVD) then refines the renders. — [depth_predictor_multiview.py L312, L436-450](https://github.com/donydchen/mvsplat360/blob/986a9917e6/src/model/encoder/costvolume/depth_predictor_multiview.py#L436-L450), [encoder_costvolume.py L334-336](https://github.com/donydchen/mvsplat360/blob/986a9917e6/src/model/encoder/encoder_costvolume.py#L334-L336)

**TranSplat (AAAI 2025, arXiv 2408.13770)**
- TranSplat uses the same `to_disparity` residual-disparity head and the ±0.5 px offset. Its depth comes from a depth-aware deformable transformer with a Depth-Anything-V2-Base prior (the README requires the DA-V2-Base weights). — [depth_predictor_trans.py L227, L440-452](https://github.com/xingyoujun/transplat/blob/aaa29a40f9/src/model/encoder/matching/depth_predictor_trans.py#L440-L452), [encoder_trans.py L251-253](https://github.com/xingyoujun/transplat/blob/aaa29a40f9/src/model/encoder/encoder_trans.py#L251-L253), [README](https://github.com/xingyoujun/transplat)

**HiSplat (ICLR 2025, arXiv 2410.06245)**
- HiSplat predicts hierarchical (coarse-to-fine) pixel-aligned Gaussians in three stages, each with its own `to_gaussians` and `to_disparity`. Stage 0 uses only the coarse cost-volume disparity. Stage 1 adds `delta_disps` (clamped to near/far). Stage 2 replaces this with `self.lim_surf(refine_out, coarse_disps, near, far)`. Means are `origins + directions * depths` (optionally divided by `xy_sin`). — [depth_predictor_multiview.py L490-506, L603-630](https://github.com/Open3DVLab/HiSplat/blob/1d08e76998/src/model/encoder/costvolume/depth_predictor_multiview.py#L603-L630), [gaussian_adapter.py L90-96](https://github.com/Open3DVLab/HiSplat/blob/1d08e76998/src/model/encoder/common/gaussian_adapter.py#L90-L96)

**GGN, Gaussian Graph Network (NeurIPS 2024, arXiv 2503.16338)**
- GGN keeps MVSplat's depth path (`to_disparity`, `fine_disps = fullres + delta`) and then sets `means = origins + directions * depths[..., None]` with NO xy offset (the bare `xy_ray` pixel grid). A graph layer mixes features between Gaussians that project to each other. "Pooling" then deduplicates: a later view's Gaussians that land within 0.5 world units of an existing one only update features/weights. Unoccupied pixels add new means. Means are never regressed in 3D. — [encoder_costvolume.py L250-330](https://github.com/shengjun-zhang/GGN/blob/82a9e2d9e7/src/model/encoder/encoder_costvolume.py#L250-L330), [depth_predictor_multiview.py L253, L369-383](https://github.com/shengjun-zhang/GGN/blob/82a9e2d9e7/src/model/encoder/costvolume/depth_predictor_multiview.py#L369-L383)

**ZPressor (NeurIPS 2025)**
- ZPressor is a plug-in bottleneck that compresses many context views into a few anchor views. It ships wrapped versions of pixelSplat, MVSplat and DepthSplat. The means parameterization is that of the host model; the MVSplat copy keeps `to_disparity`. — [ZPressor mvsplat depth_predictor_multiview.py L261, L381-395](https://github.com/ziplab/ZPressor/blob/a42afa76db/mvsplat/src/model/encoder/costvolume/depth_predictor_multiview.py#L381-L395), [README](https://github.com/ziplab/ZPressor)

**FreeSplat (NeurIPS 2024, arXiv 2405.17958)**
- In FreeSplat, `offset_xy = torch.zeros_like(...)`, so there is no lateral offset. One `depth_decoder` outputs depth (`depth_pred_s-1_b1hw`), density and Gaussian features from the same decoder output. Means are back-projected from depth through an Open3D-style `Create_from_depth_map(...).project(depth, extrinsic)`. Pixel-wise Triplet Fusion (`fuse_gaussians`) then merges overlapping Gaussians across views. — [encoder_freesplat.py L297-325, L431-470](https://github.com/wangys16/FreeSplat/blob/47626b57d0/src/model/encoder/encoder_freesplat.py#L297-L325), [gaussian_adapter.py L174-186](https://github.com/wangys16/FreeSplat/blob/47626b57d0/src/model/encoder/common/gaussian_adapter.py#L174-L186)

**eFreeSplat (NeurIPS 2024, arXiv 2410.22817)**
- eFreeSplat uses `μ = o + d·d_u` (Eq. 1). A cross-view U-Net predicts depths and Gaussian features from CroCo-v2 ViT-B features. "Iterative Cross-view Gaussians Alignment" updates them twice by `Δd = d · S2` and `ΔG = φ([G‖S1])·S2`, where `S2` is a warped-feature similarity. A second U-Net then predicts Σ, α and SH. — [arXiv 2410.22817](https://arxiv.org/abs/2410.22817)

**VolSplat (ECCV 2026, arXiv 2509.19297)**
- VolSplat builds a DepthSplat-style depth module (UniMatch cost volume + Depth Anything V2). It unprojects every pixel and quantizes the points with `round(p / voxel_resolution)`. `aggregated_points` is the MEAN of the points in each voxel. A sparse 3D U-Net (MinkowskiEngine) then runs, followed by `SparseGaussianHead`, which outputs 38 channels per occupied voxel. — [me_fea.py L30-56](https://github.com/ziplab/VolSplat/blob/a5985ecd39/src/model/encoder/common/me_fea.py#L30-L56), [encoder_volsplat.py L125-153, L294-345](https://github.com/ziplab/VolSplat/blob/a5985ecd39/src/model/encoder/encoder_volsplat.py#L294-L345)
- Center: `offset_xyz = offset_xyz.sigmoid(); offset_world = (offset_xyz - 0.5) * voxel_resolution * 3; means = xyz + offset_world`. This is a free-direction 3D offset, but bounded to ±1.5 voxel. — [gaussian_adapter_depth.py L121-130](https://github.com/ziplab/VolSplat/blob/a5985ecd39/src/model/encoder/common/gaussian_adapter_depth.py#L121-L130). The paper states `μ = r·(σ(μ̄) − 0.5) + Center`, with r = 3× voxel size. — [arXiv 2509.19297](https://arxiv.org/abs/2509.19297)

**ReSplat (ECCV 2026, arXiv 2510.08575; DepthSplat authors)**
- Stage 1 (init) runs the DepthSplat architecture at 1/4 resolution (16× fewer Gaussians). The point cloud is used as Gaussian centers (`means = origins + directions * depths`, still with the sigmoid ±0.5 px xy offset). — [encoder_resplat.py L660-706](https://github.com/dbuck/resplat/blob/cc4594af97/src/model/encoder/encoder_resplat.py#L660-L706); paper §3.1 [arXiv 2510.08575](https://arxiv.org/abs/2510.08575)
- Stage 2 (recurrent): a kNN-attention update module plus `update_head`, a 4-layer MLP with a zero-initialized last layer. They predict deltas for ALL parameters, and the means update is UNBOUNDED and additive in world space: `delta_means, delta_scales, ... = delta_gaussians.split(...)`, then `prev_means = (prev_means + delta_means)`. — [encoder_resplat.py L248-320, L1015-1036](https://github.com/dbuck/resplat/blob/cc4594af97/src/model/encoder/encoder_resplat.py#L1015-L1036)
- The paper's per-attribute analysis: "the recurrent module primarily refines geometry and base appearance (Gaussian centers, scales, and base colors)". — [arXiv 2510.08575 appendix](https://arxiv.org/abs/2510.08575)

**Generative Densification (CVPR 2025, arXiv 2412.06234)**
- This method densifies coarse Gaussians from feed-forward models (applied to MVSplat for scenes and LaRa for objects) by upsampling their features and generating fine Gaussians in one forward pass. — [arXiv 2412.06234](https://arxiv.org/abs/2412.06234), [CVPR page](https://openaccess.thecvf.com/content/CVPR2025/html/Nam_Generative_Densification_Learning_to_Densify_Gaussians_for_High-Fidelity_Generalizable_3D_CVPR_2025_paper.html)

**Newer (2026) posed methods that place centers freely (for the report writer; I read only the abstract/method)**
- GSteeR (arXiv 2612.07225, Dec 2026) is a recurrent refiner that runs on a FROZEN feed-forward backbone. It predicts per-Gaussian corrections in anchor-view ray space: a normalized image-plane shift (u, v) plus a log-depth update, i.e. a full 3D move. It also splits Gaussians. It is trained with L1 + 0.05·LPIPS plus an opacity sparsity term. The paper reports zero-shot transfer to ReSplat, YoNoSplat, TokenGS and SPFSplat, and DepthSplat + GSteeR-X at 2K. — [arXiv 2612.07225](https://arxiv.org/abs/2612.07225)
- GeoGSplat (arXiv 2610.36760) is posed and non-pixel-aligned. Anchors and a triplane yield dense points `X = X̄ + r·ΔX`, and Gaussian centers are `μ = x + Δμ`. Its training uses Chamfer losses against GT points (NOT photometric-only). — [arXiv 2610.36760](https://arxiv.org/abs/2610.36760)
- ZipSplat (arXiv 2606.05102) uses freely placed Gaussians decoded from scene tokens. It is pose-free (DA3-Giant backbone), so out of this posed scope. It reports DepthSplat/VolSplat/ZPressor as posed baselines. — [arXiv 2606.05102](https://arxiv.org/abs/2606.05102)

### Inferences
- For the stated problem (a 3D loss cannot move centers along the ray), the MVSplat family already differs structurally from DepthSplat. A ~76K-param conv head (`to_disparity`) outputs a residual inverse depth with no sigmoid bound. Together with `to_gaussians` (xy offset ±0.5 px), the trainable pair can move every center anywhere inside its pixel's frustum slice between near and far. Inferred from code.
- pixelSplat's depth is set by a sampled discrete bucket, with gradient only through the sigmoid intra-bucket offset and through opacity (= pdf). A 3D loss could therefore only move centers within one disparity bucket per step. This makes it a poor fit despite its small `Linear` depth head. Inferred from code.
- ReSplat is the only candidate found whose published training recipe is exactly "frozen initializer + trainable head that moves means freely in 3D, photometric loss only".

### Gaps
- I did not inspect TranSplat's depth-prior fusion or HiSplat's `lim_surf` internals (the `def lim_surf` grep returned nothing; it is likely a module attribute). Its exact range limit is unverified.
- eFreeSplat code: search found only the project page (tatakai1.github.io/efreesplat). `github.com/tatakai1/eFreeSplat` and `MinJIn02/eFreeSplat` do not exist, so I could verify no code.
- Generative Densification: the public repo contains only the object-level (LaRa/Gobjaverse) code and checkpoints. I found no scene-level (MVSplat-based) code, so its exact offset parameterization in code is unverified.
- ReSplat code was read from `github.com/dbuck/resplat`, whose single commit is authored by haofeixu (2026-03-24). The official `github.com/cvg/resplat` exists (git ls-remote HEAD cae7ddc), but I did not diff the two.

## Q2. Which module outputs positions, is there a separate lightweight head that can be fine-tuned alone, and how big is it?

### Takeaway
MVSplat-family models have two small conv heads after the depth-refinement U-Net. `to_disparity` (residual disparity + opacity, ~76K params) and `to_gaussians` (xy offset + Σ + SH, ~0.42M params at SH degree 4) are cleanly separable from a 12M-param model. ReSplat's recurrent module is 14-15M params on top of a frozen 62-209M initializer, and its last stage `update_head` is a 4-layer MLP. VolSplat's position offset comes from `SparseGaussianHead` after a trainable sparse 3D U-Net, so a "head-only" variant would freeze the U-Net.

### Cited Findings
- MVSplat `to_disparity` = `Conv2d(64,128,3) → GELU → Conv2d(128, 2*gpp, 3)` takes `refine_out` (depth U-Net features, 64 ch). `to_gaussians` = `Conv2d(195, 2·84, 3) → GELU → Conv2d(168, 84, 3)` takes `[refine_out, image, proj_feat]`, with `gaussian_raw_channels = num_surfaces*(d_in+2)`. — [depth_predictor_multiview.py L236-260](https://github.com/donydchen/mvsplat/blob/01f9a28edb/src/model/encoder/costvolume/depth_predictor_multiview.py#L236-L260), [encoder_costvolume.py L82-119](https://github.com/donydchen/mvsplat/blob/01f9a28edb/src/model/encoder/encoder_costvolume.py#L82-L119), [costvolume.yaml (d_feature 128, depth_unet_feat_dim 64, sh_degree 4)](https://github.com/donydchen/mvsplat/blob/01f9a28edb/config/model/encoder/costvolume.yaml)
- MVSplat's total is 12.0M params, versus 125.4M for pixelSplat. — [arXiv 2403.14627 Table 1](https://arxiv.org/abs/2403.14627)
- ReSplat-Base has 223M params (209M init + 14M recurrent). ReSplat-Small has 77M (62M + 15M). Large has 559M. "The Gaussian updates are decoded with a lightweight head (four-layer MLP)". Init Gaussians use a two-layer-MLP Gaussian head. — [arXiv 2510.08575 §3, §4](https://arxiv.org/abs/2510.08575)
- ReSplat's `update_head` = 4× Linear(256→256…→out) with the last layer zero-initialized. Its ImageNet ResNet-18 feature extractor for the rendering error is frozen inside the module. — [encoder_resplat.py L289-333](https://github.com/dbuck/resplat/blob/cc4594af97/src/model/encoder/encoder_resplat.py#L289-L333)
- VolSplat: `gaussian_regressor` (2 conv) → sparse 3D U-Net (`SparseUNetWithAttention`, 3 blocks) → `SparseGaussianHead(in_channels, d_in+3+1)`. The position offset is part of the head output. — [encoder_volsplat.py L127-153](https://github.com/ziplab/VolSplat/blob/a5985ecd39/src/model/encoder/encoder_volsplat.py#L127-L153)
- eFreeSplat: the alignment U-Net channels are [32, 32, 64, 128, 256]. The Gaussian-parameter U-Net uses fixed 32 channels, on top of a CroCo-v2 ViT-B encoder + decoder. — [arXiv 2410.22817 App. C](https://arxiv.org/abs/2410.22817)

### Inferences
- Arithmetic from the configs, not a published number. MVSplat `to_disparity` = 64·128·9+128 + 128·2·9+2 ≈ 76.2K params. `to_gaussians` ≈ 195·168·9+168 + 168·84·9+84 ≈ 422K params. Together they are ~0.5M, about 4% of MVSplat's 12M. This is comparable to (or smaller than) DepthSplat's `gaussian_head`. TranSplat, HiSplat (per stage), GGN and ZPressor-MVSplat reuse these heads, but their input widths may differ (unverified).
- Fine-tuning only `to_disparity` + `to_gaussians` (backbone and depth U-Net frozen) gives a direct analogue of the current DepthSplat experiment, with along-ray freedom added.
- For ReSplat, the closest analogue of "train only a small head" is training `update_head` alone with `update_module` frozen, or training the whole 14-15M recurrent module, which is the paper's own stage-2 recipe.

### Gaps
- I found no published param counts for TranSplat, HiSplat, GGN, FreeSplat, eFreeSplat or VolSplat totals. HiSplat's README says its checkpoints are ~1.04 GB including optimizer state, which suggests a large model (DINOv2-B + UniMatch), but the exact count is unverified.

## Q3. Total params, input views, resolution, training data and losses (photometric only?)

### Takeaway
Every candidate except GeoGSplat is trained photometric-only (MSE/L1 + LPIPS, sometimes with a depth smoothness term). Most are 2-view 256×256 RE10K/ACID models. DL3DV-trained posed models with released weights are essentially DepthSplat, ZPressor-DepthSplat, MVSplat360 and ReSplat.

### Cited Findings
- **pixelSplat**: 125.4M params, 2 views, 256×256, RE10K/ACID, photometric (it needs extra depth-regularized fine-tuning for clean geometry). — [arXiv 2403.14627](https://arxiv.org/abs/2403.14627); 3-view config and "a lot of GPU memory" for more views — [README](https://github.com/dcharatan/pixelsplat)
- **MVSplat**: 12.0M params. Default 2 views + 4 targets, 256×256, RE10K/ACID, 128 depth candidates, MSE ×1 + LPIPS ×0.05, 300k iterations on 1 A100, batch 14. — [arXiv 2403.14627](https://arxiv.org/abs/2403.14627)
- **eFreeSplat**: 2 views, 256×256, RE10K/ACID, MSE ×1 + LPIPS ×0.05, 4× RTX-4090 at batch 4 per GPU. 2452 MB GPU memory at inference with 2 alignment iterations. — [arXiv 2410.22817](https://arxiv.org/abs/2410.22817)
- **VolSplat**: trained with 6 input views and 8 targets at 256×256 on RE10K, then fine-tuned on ScanNet. MSE + 0.05·LPIPS. 150k iterations on 4× H20 at total batch 4. — [arXiv 2509.19297](https://arxiv.org/abs/2509.19297)
- **ReSplat**: stage 1 uses L1 + 0.5·perceptual + 0.01·depth-smoothness (no GT depth). Stage 2 freezes the init model and uses the rendering loss only, with exponentially weighted per-iteration supervision. 2 to 32 views, 256×256 to 540×960, DL3DV/RE10K/ACID, 16 GH200. — [arXiv 2510.08575](https://arxiv.org/abs/2510.08575)
- **MVSplat360**: DL3DV/RE10K, 5 context views at 480p in the example config (`dl3dv_480P_ctx5_tgt56`). — [README](https://github.com/donydchen/mvsplat360)
- **ZPressor**: DepthSplat+ZPressor at 256×448 on RE10K+DL3DV with up to 50 views (`n50`). MVSplat/pixelSplat+ZPressor on RE10K. — [README](https://github.com/ziplab/ZPressor)
- **FreeSplat**: ScanNet (2/3-view, plus "fvt" with 10-30 views) and Replica. A RE10K 2-view setting exists. — [README](https://github.com/wangys16/FreeSplat)
- **GeoGSplat** (contrast): it trains with Chamfer geometry losses first (15k iterations) and then adds rendering, on ScanNet++/ARKitScenes/BlendedMVS/CO3D/WildRGB-D, using 128 L20 GPUs. — [arXiv 2610.36760](https://arxiv.org/abs/2610.36760)

### Inferences
- Photometric-only pretraining is the norm, so a "photometric vs photometric+3D loss" head ablation is meaningful on any of them. GeoGSplat is the counterexample: it shows that adding Chamfer loss to a free-center model (TokenGS) cut CD from 0.460 to 0.038 on DTU. That number suggests free-center heads benefit strongly from 3D supervision. — [arXiv 2610.36760 Table 4](https://arxiv.org/abs/2610.36760)

### Gaps
- I did not extract exact training configs for TranSplat, HiSplat or GGN from their papers. They follow the MVSplat RE10K/ACID 2-view protocol per their READMEs and eval scripts.

## Q4. Public code and pretrained checkpoints (DL3DV? RE10K?)

### Takeaway
Code plus DL3DV weights exist for ReSplat (DL3DV 256×448 8/16/32 views; RE10K 256×256 2 views), MVSplat360 (DL3DV 480p) and ZPressor-DepthSplat (DL3DV 256×448). The MVSplat family proper (MVSplat, TranSplat, HiSplat, GGN), pixelSplat and VolSplat have RE10K (+ACID) weights only. I found no code for eFreeSplat, and no scene-level code for Generative Densification.

### Cited Findings
- **pixelSplat**: RE10K and ACID checkpoints (Google Drive), including ablations. — [README](https://github.com/dcharatan/pixelsplat)
- **MVSplat**: `re10k.ckpt` and `acid.ckpt` (Google Drive). — [README](https://github.com/donydchen/mvsplat)
- **MVSplat360**: `dl3dv_480p.ckpt` on HF (`donydchen/mvsplat360`), plus a 5-scene `dl3dv_tiny`. — [README](https://github.com/donydchen/mvsplat360)
- **TranSplat**: RE10K and ACID checkpoints on HF (`xingyoujun/transplat`). It needs Depth-Anything-V2-Base weights. — [README](https://github.com/xingyoujun/transplat)
- **HiSplat**: `hisplat_re10k.ckpt` and `hisplat_acid.ckpt` (Google Drive/Baidu), ~1.04 GB including optimizer state. "Release all checkpoints" is still unchecked. — [README](https://github.com/Open3DVLab/HiSplat)
- **GGN**: `re10k_new.ckpt` and `acid_new.ckpt`, plus `*_init.ckpt` (Google Drive). — [README](https://github.com/shengjun-zhang/GGN)
- **FreeSplat**: checkpoints for ScanNet 2-view/fvt (Google Drive). For RE10K the README refers to "your trained" `re10k_2views.ckpt`. — [README](https://github.com/wangys16/FreeSplat)
- **ZPressor**: `depthsplat-dl3dv-{baseline,zpressor}-n50-256x448` (RE10K+DL3DV) and mvsplat/pixelsplat RE10K n200 variants on HF `lhmd/ZPressor`. — [README](https://github.com/ziplab/ZPressor)
- **VolSplat**: code and checkpoints were released 2025-12-21: `volsplat-re10k-256x256`, plus retrained RE10K baselines for pixelSplat, MVSplat, TranSplat, DepthSplat and GGN (HF `lhmd/VolSplat`). — [README](https://github.com/ziplab/VolSplat), [HF](https://huggingface.co/lhmd/VolSplat)
- **ReSplat**: model zoo with `resplat-{small,base,large}-dl3dv-256x448-view8` (76/223/559M), base-dl3dv view16/view32 at 256×448, base-dl3dv 512×960/540×960, and `resplat-base-re10k-256x256-view2`. Depth-init models are fine-tuned from DepthSplat with log-depth sampling. — [MODEL_ZOO.md](https://github.com/dbuck/resplat/blob/cc4594af97/MODEL_ZOO.md), official code [github.com/cvg/resplat](https://github.com/cvg/resplat) per [arXiv 2510.08575](https://arxiv.org/abs/2510.08575)
- **Generative Densification**: repo with object-level Gobjaverse/GSO/Co3D checkpoints (HF `Xiang12yu/GDM-object`). — [README](https://github.com/stnamjef/GenerativeDensification)
- **eFreeSplat**: only a project page was found. — [NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/45ed1a72597594c097152ef9cc187762-Abstract.html)

### Inferences
- For a DL3DV single-scene overfit (the SceneSplat GT is DL3DV), the only drop-in pretrained posed models with a free-3D-position head are ReSplat-DL3DV. Its init is itself a DepthSplat derivative, which keeps the comparison close to the current setup.
- The MVSplat backbone inside MVSplat360's DL3DV checkpoint might be extractable as a DL3DV MVSplat with `to_disparity`. I have not verified whether the checkpoint separates the MVSplat encoder weights or whether they are usable without SVD.

### Gaps
- GSteeR and GeoGSplat code/checkpoint availability was not checked (2026 preprints).
- Whether DepthSplat's own MODEL_ZOO includes MVSplat-DL3DV baselines was not checked.

## Q5. GPU memory / feasibility on an 11 GB RTX 2080 Ti (fp16 only, no bf16) at ~256×448 with 2-6 context views

### Takeaway
Head-only fine-tuning of MVSplat/TranSplat/GGN at 256×448 with 2-6 views should fit easily, because the backbone runs without gradients and the model has 12M params. This is an inference from model size, not a measured number. ReSplat is feasible in principle (16× fewer Gaussians, and the init runs under `no_grad` in stage 2), but its stack (torch 2.7/cu128, gsplat 1.5.3, bf16 autocast flags on by default) needs porting. MVSplat360 inference needs ≥22 GB, so it is out. pixelSplat beyond 2 views is impractical. VolSplat needs MinkowskiEngine.

### Cited Findings
- MVSplat inference takes 0.044 s total for 2 views (encoder 0.043 s) on an A100. Training on one 80 GB A100 at batch 14; "can also be trained on multiple GPUs with smaller RAM by setting a smaller batch size". — [arXiv 2403.14627](https://arxiv.org/abs/2403.14627), [README](https://github.com/donydchen/mvsplat)
- pixelSplat's training config "requires a single GPU with 80 GB of VRAM". — [README](https://github.com/dcharatan/pixelsplat). In VolSplat's retrained baselines, pixelSplat is OOM at 12 and 24 views on a 96 GB GPU. — [arXiv 2509.19297 Table 1](https://arxiv.org/abs/2509.19297)
- MVSplat360's DL3DV evaluation "requires at least 22G VRAM", and video rendering ≥38 GB. — [README](https://github.com/donydchen/mvsplat360)
- TranSplat was trained on 7× RTX 3090 (24 GB). — [README](https://github.com/xingyoujun/transplat)
- VolSplat inference uses 4.65 GB VRAM with 6 views at 256×256 (H20), and the voxel-size ablation reports ~9 GB "Memory" at 12 views. It depends on MinkowskiEngine (bundled, patched for CUDA 12). — [arXiv 2509.19297 App. B, Table 4](https://arxiv.org/abs/2509.19297), [README](https://github.com/ziplab/VolSplat)
- eFreeSplat inference uses 2.4-2.5 GB at 2 views, 256×256. — [arXiv 2410.22817 Table 4](https://arxiv.org/abs/2410.22817)
- ReSplat: stage-2 training wraps the encoder (init model) in `torch.no_grad()` when `num_refine > 0`, and detaches the initial Gaussians. — [model_wrapper.py L290-296](https://github.com/dbuck/resplat/blob/cc4594af97/src/model/model_wrapper.py#L290-L296), [encoder_resplat.py L786-798](https://github.com/dbuck/resplat/blob/cc4594af97/src/model/encoder/encoder_resplat.py#L786-L798). Config defaults are `pt_head_amp: true` and `pt_update_amp: true`, i.e. bf16 autocast (16 `bfloat16` uses in `src/`). — [resplat.yaml L92-93](https://github.com/dbuck/resplat/blob/cc4594af97/config/model/encoder/resplat.yaml#L92-L93). Requirements are Python 3.12, PyTorch 2.7.0, CUDA 12.8, gsplat 1.5.3 and a compiled `pointops` kNN. — [README](https://github.com/dbuck/resplat)
- ReSplat profiling at 8 views, 256×448: init 0.149 s (depth 0.111 s), each recurrent step 0.022 s. — [arXiv 2510.08575 Table S7](https://arxiv.org/abs/2510.08575)
- ReSplat's recipe trains with 8 context + 6 target views at batch 1 per GPU for refine. — [scripts/dl3dv_view8_256x448_base_refine.sh](https://github.com/dbuck/resplat/blob/cc4594af97/scripts/dl3dv_view8_256x448_base_refine.sh)

### Inferences
- MVSplat family at 256×448, 2-6 views: the backbone and depth U-Net run frozen (`no_grad` or `requires_grad=False`), and only the two heads plus the rasterizer/LPIPS backward hold activations. The current DepthSplat A1/A2 runs already fit in 11 GB with a heavier backbone. Expected peak is a few GB. This is unmeasured.
- ReSplat on a 2080 Ti: set `pt_head_amp=false` and `pt_update_amp=false` (bf16 has no hardware support on sm_75), or switch to fp16 autocast (overflow risk is unknown). torch 2.7/cu128 still supports sm_75 in my understanding, but I have not verified this, and gsplat must be built for sm_75. 8 views at 256×448 give 8·256·448/16 ≈ 57K Gaussians, which is small. The ViT-B init (209M) running under `no_grad` should fit. The project's shared venv (torch 2.4/cu124) would need a separate environment.
- VolSplat: building MinkowskiEngine for sm_75 plus CUDA 12 is a known pain point. Inference at 6 views is below 5 GB, so head-only training is likely feasible but unverified.

### Gaps
- No source reports training memory at 256×448 for MVSplat, TranSplat, HiSplat or GGN. No source reports ReSplat memory on 11 GB cards. Whether gsplat 1.5.3 and pointops compile and run on sm_75 is unverified.

## Q6. Suitability verdict for the head-only photometric vs photometric+3D-loss overfit experiment

### Takeaway
Ranking for "a small trainable head can move Gaussian centers in 3D, originally photometric-only, posed, ideally DL3DV":
1. ReSplat (best conceptual fit).
2. MVSplat family via `to_disparity` + `to_gaussians` (cheapest, gives along-ray freedom).
3. VolSplat (bounded 3D offset, RE10K only).

Not suitable: pixelSplat, FreeSplat, eFreeSplat (no code), MVSplat360 (memory), ZPressor (inherits its host; no new position freedom), GGN (no xy offset; dedup instead of moving), Generative Densification (no scene code).

### Cited Findings
- ReSplat's stage 2 "freeze[s] our initial reconstruction model and train[s] only the recurrent model end-to-end" with a rendering loss. The update predicts additive deltas to all Gaussian parameters, including means, and mostly changes "centers, scales, and base colors". — [arXiv 2510.08575](https://arxiv.org/abs/2510.08575); code `prev_means = prev_means + delta_means` — [encoder_resplat.py L1036](https://github.com/dbuck/resplat/blob/cc4594af97/src/model/encoder/encoder_resplat.py#L1036)
- The ReSplat recurrent model also improves MVSplat initializations ("consistently improves across different initializations"). — [arXiv 2510.08575 Fig. 6](https://arxiv.org/abs/2510.08575)
- MVSplat-family residual disparity: `fine_disps = (fullres_disps + delta_disps).clamp(1/far, 1/near)` from the separate `to_disparity` conv head. — [MVSplat code](https://github.com/donydchen/mvsplat/blob/01f9a28edb/src/model/encoder/costvolume/depth_predictor_multiview.py#L392-L398)
- VolSplat's offset is bounded by `(sigmoid − 0.5)·3·voxel_resolution`. — [gaussian_adapter_depth.py L127-130](https://github.com/ziplab/VolSplat/blob/a5985ecd39/src/model/encoder/common/gaussian_adapter_depth.py#L127-L130)
- GSteeR is a refiner trained on frozen backbones that applies ray-space (image-plane + log-depth) corrections and transfers zero-shot to unseen backbones. It was applied to DepthSplat at 2K (+7.99 dB over low-resolution DepthSplat). — [arXiv 2612.07225](https://arxiv.org/abs/2612.07225)

### Inferences
- **ReSplat (recommended if porting is acceptable).** Its frozen init is DepthSplat-derived, so results stay comparable to DepthSplat. The trainable module (14-15M; or only the 4-layer `update_head`) outputs unbounded world-space `delta_means`, so Chamfer gradients act directly on centers. A DL3DV 256×448 8-view checkpoint exists, and the stage-2 recipe is already "frozen backbone + photometric". Caveats: the Gaussian count is 1/16 of the per-pixel count, which differs from SceneSplat GT density and matters for Chamfer and opacity matching. It also needs a separate env (torch 2.7, gsplat) and bf16 disabled. The "head" is a recurrent kNN-attention network with rendering-error feedback, not a one-shot conv head, so a "head-only" claim needs that nuance.
- **MVSplat family (recommended as the cheap, closest-to-current-setup control).** Fine-tune `to_disparity` + `to_gaussians` (~0.5M) on frozen MVSplat/TranSplat/GGN. The 3D loss can then move centers along the ray (unbounded residual disparity) and ±0.5 px laterally, which directly tests the hypothesis "the along-ray restriction blocks the 3D loss". Caveats: only RE10K/ACID checkpoints (DL3DV only via MVSplat360's backbone, unverified). The delta lives in disparity space, so far points move a lot per unit. Opacity comes from `to_disparity` too, which couples the opacity loss with position.
- **VolSplat (possible, weaker).** It has a true 3D offset but bounded to ±1.5 voxels, so it cannot fix gross depth errors. Its head sits behind a trainable sparse 3D U-Net. Checkpoints are RE10K only. It also needs MinkowskiEngine.
- **A DepthSplat-native option worth flagging to the team.** GSteeR-style ray-space refiners (or porting MVSplat's `to_disparity` idea as a new zero-initialized residual-depth head on DepthSplat's features) would keep the existing DepthSplat/DL3DV setup and add along-ray freedom with minimal upstream edits. This is my suggestion, not from a source.
- **Not suitable.** pixelSplat (sampled discrete depth, gradient only within a bucket; heavy). FreeSplat (no xy offset; depth and Gaussian features from one shared decoder; indoor ScanNet focus). eFreeSplat (no code found). MVSplat360 (≥22 GB inference; SVD). ZPressor (plug-in that inherits its host's parameterization). GGN (no lateral offset; merges by feature pooling). Generative Densification (scene code unreleased).

### Gaps
- No source runs a "3D loss on a head-only fine-tune" for any of these models, so the expected effect size is unknown.
- Whether ReSplat's update module stays stable when its rendering-error input is combined with an external Chamfer/opacity/scale loss is untested.
- Whether GSteeR releases code/checkpoints, and its parameter count, was not checked.
