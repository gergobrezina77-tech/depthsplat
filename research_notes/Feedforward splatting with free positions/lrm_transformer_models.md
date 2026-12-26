# LRM-style transformer feed-forward 3DGS models as DepthSplat alternatives (Gaussian-center parameterization, head-only fine-tuning, 11 GB feasibility)

Scope note: research done 2026-12-14. Code facts were checked against shallow clones of the repos at the commit hashes in the links. Head parameter counts marked "(derived)" are my arithmetic from the layer shapes in the code (Linear without bias: `in_dim × out_dim`). They are not numbers the authors report.

Shorthand used below. **Ray-distance head**: the last linear layer outputs a scalar `t` per pixel, and the center is `xyz = ray_o + t · ray_d`. **Direct xyz**: the head outputs 3 free coordinates.

## Q1. How are Gaussian means parameterized, and which head outputs them?

### Takeaway
Almost every open scene-level LRM (GS-LRM, its unofficial port, Long-LRM, iLRM, tttLRM, BTimer, GRM) uses the GS-LRM recipe. One bias-free linear "unpatchify" layer outputs all attributes, and the center is pixel-aligned: `xyz = ray_o + t·ray_d`. The distance `t` comes from a sigmoid of the head output, mapped either between near and far or to `sigmoid × max_dist` with max_dist = 500. So the *same lightweight head* can move a Gaussian anywhere along its ray, which DepthSplat's `gaussian_head` cannot. Moving it off the ray is impossible or limited to sub-pixel/patch offsets. The exceptions are object-level models: LGM and Gamba use direct xyz clamped to a box, and LaRa uses a voxel center plus a bounded offset.

### Cited Findings
**GS-LRM (Adobe, ECCV 2024)**
- The head is "a single linear layer" that is unpatchified to per-pixel Gaussians with q = 12 channels: 3 RGB, 3 scale, 4 rotation, 1 opacity, 1 ray distance. The center is `xyz = ray_o + t · ray_d` — [GS-LRM arXiv 2404.19702, Sec. 3.1](https://arxiv.org/abs/2404.19702)
- Distance activation (Appendix A.4): `ω = σ(G_distance)`, `t = (1−ω)·d_near + ω·d_far`. Objects use d_near = 0.1, d_far = 4.5, and XYZ is clipped to [−1,1]³. Scenes use d_near = 0.0, d_far = 500. Scale is `min(exp(G−2.3), 0.3)` and opacity is `σ(G−2.0)`. There are no bias terms anywhere in the model — [GS-LRM arXiv 2404.19702, App. A.2/A.4, Alg. 1](https://arxiv.org/abs/2404.19702)
- There is a LayerNorm before the unpatchify linear. Scene camera poses are normalized to the mean pose and scaled so cameras lie in [−1,1]³ — [GS-LRM arXiv 2404.19702, Sec. 4.2, App. A.5](https://arxiv.org/abs/2404.19702)

**GS-LRM unofficial reimplementation (OpenRobotLab, now redirects to Sage-PhysicalAI/gs-lrm-unofficial)**
- The head is `LayerNorm → Linear(attn_dim, (1 + 3·(sh+1)² + 3 + 4 + 1)·p²)`. It splits into `dist, feature, scale, rotation, opacity`, then `w = dist.sigmoid()` and `xyz = ray_o + ray_d * (near*(1-w) + far*w)`, with near/far read per batch from `context['near'] / context['far']` — [encoder_lrm.py L117-121, L225-238](https://github.com/Sage-PhysicalAI/gs-lrm-unofficial/blob/6fe1104d5fe7176b866b877f3ff798b40849d0d0/src/model/encoder/encoder_lrm.py#L225-L238)
- Config: patch 8, attn_dim 1024, 24 layers, SH degree 0, scale_bias −2.3, scale_max 0.3, opacity_bias −2.0 — [config/model/encoder/lrm.yaml](https://github.com/Sage-PhysicalAI/gs-lrm-unofficial/blob/6fe1104d5fe7176b866b877f3ff798b40849d0d0/config/model/encoder/lrm.yaml)

**Long-LRM (ICCV 2025) — official "self-reimplemented" code**
- The paper says it decodes "per-pixel Gaussian parameters from the output tokens using a linear layer" and aligns "the per-pixel Gaussians to the camera rays originated from the pixels" — [Long-LRM arXiv 2410.12781, Sec. 3.1, App. B](https://arxiv.org/abs/2410.12781)
- In code, the head is `tokenDecoder = LayerNorm(dim_out) → Linear(dim_out, (3 + (sh+1)²·3 + 3 + 4 + 1)·patch_out², bias=False)` — [model/llrm.py L199-205](https://github.com/arthurhero/Long-LRM/blob/0e89431a964b8a7e2fdec24e3ca5ec74a26dcafc/model/llrm.py#L199-L205)
- Position code: the head still emits **3 "xyz" channels**. With `align_to_pixel=True` (the default), `dist = xyz.mean(dim=-1, keepdim=True).sigmoid() * max_dist` and then `xyz = dist * ray_d + ray_o`. When `align_to_pixel=False`, the raw 3-channel output is used directly as unbounded world xyz — [model/llrm.py L322-330](https://github.com/arthurhero/Long-LRM/blob/0e89431a964b8a7e2fdec24e3ca5ec74a26dcafc/model/llrm.py#L322-L330)
- Sample config: `max_dist: 500.0`, `scale_bias: -6.9`, `scale_max: -1.2` (the clamp is applied before exp), `opacity_bias: -2.0` — [configs/7m1t_tm.yaml L25-31](https://github.com/arthurhero/Long-LRM/blob/0e89431a964b8a7e2fdec24e3ca5ec74a26dcafc/configs/7m1t_tm.yaml#L25-L31)

**Long-LRM++ (arXiv 2512.10267, CVPR 2026 Findings)**
- It predicts K = 16 *feature* Gaussians per token through a linear projection. Each has a 2D offset from the patch center, a "camera-ray–aligned depth", rotation, opacity, scale, and a 32-dim feature instead of color. The Gaussians are "free to distribute anywhere in 3D space". Rendering goes through a 5-layer transformer target-frame decoder, so the Gaussians do not carry color directly — [Long-LRM++ arXiv 2512.10267, Sec. 3.2-3.4, 4.1](https://arxiv.org/abs/2512.10267)

**iLRM (CVPR 2026)**
- The paper says a single linear layer outputs 16 channels: μ uses 5 channels (2 for an xy offset, 3 for depth that are averaged), then 1 opacity, 3 scale, 4 rotation and 3 color. Activations follow GS-LRM, and the xy offset is limited to "within a single pixel of viewpoint resolution" — [iLRM arXiv 2507.23277, Supp. A](https://arxiv.org/abs/2507.23277)
- The released RE10K code (main branch) splits `[3, 3, 3, 4, 1]` (xyz, rgb, scale, rot, opacity) with **no xy offset**. It computes `depths = xyz.mean(dim=-1, keepdim=True).sigmoid() * 500.0`, then `xyz_world = depths * ray_d + ray_o`, in fp32 with autocast off — [src/model/encoder/scalable/scaler.py L161-171](https://github.com/Gynjn/iLRM/blob/9699c3521ade20dd0a7cf99783f620801423aa3a/src/model/encoder/scalable/scaler.py#L161-L171). The paper and code disagree about the xy offset (flagged).
- The Gaussians are aligned to *viewpoint tokens* (Plücker-only queries, optionally at half resolution), not directly to input pixels. Image tokens enter only through cross-attention — [iLRM arXiv 2507.23277, Sec. 3.2](https://arxiv.org/abs/2507.23277)

**tttLRM (CVPR 2026, Adobe/UPenn)**
- Paper: "For Gaussian positions, we first decode the depth of each pixel and use a range function (object-centric for object data and linear for scene data) to convert it to real depth", then unproject along known rays. The Gaussians are aligned to *virtual views* that query the TTT fast weights — [tttLRM arXiv 2602.20160, Sec. 3.2](https://arxiv.org/abs/2602.20160)
- Code: `decoder = LayerNorm → Linear(768, (3+(sh+1)²·3+3+4+1)·p², bias=False)`. Then `xyz = xyz.mean(dim=2, keepdim=True).sigmoid() * max_dist` (default 500) and `xyz = virtual['ray_o'] + xyz * virtual['ray_d']` — [model/model.py L166-170, L335-343](https://github.com/cwchenwang/tttLRM/blob/91334c178850b05670373e1256a733025d187911/model/model.py#L335-L343)

**BTimer (NVIDIA, NeurIPS 2025)**
- "Each corresponding output token … is decoded into 3DGS parameters G ∈ R^{8×8×12} using a single linear layer". It uses a ray distance τ with `μ = o + τ d`. The τ activation is not stated in the paper — [BTimer arXiv 2412.03526, Sec. 3.1](https://arxiv.org/abs/2412.03526)

**GRM (Stanford, ECCV 2024)**
- `μ = c_o + τ r` with 12 channels (depth τ, rotation, scale, opacity, SH DC). The attributes come from "separate linear heads" after a transformer upsampler with PixelShuffle and windowed attention. Supp. Table 1 lists "Position activation: None" — [GRM arXiv 2403.14621, Sec. 3.1-3.2, Supp. Tab. 1](https://arxiv.org/abs/2403.14621)
- In GRM's ablation, predicting XYZ directly instead of depth lowered PSNR from 29.48 to 28.61, because "Without the constraint of camera rays, the positions … become unstructured, making it prone to getting stuck at local minima" — [GRM arXiv 2403.14621, Tab. 4 / Sec. 4.5](https://arxiv.org/abs/2403.14621)

**LGM (object-level, ECCV 2024)**
- Direct xyz: a U-Net is followed by a final `nn.Conv2d(14, 14, kernel_size=1)`, with `pos_act = lambda x: x.clamp(-1, 1)` and `pos = self.pos_act(x[..., 0:3])` — [core/models.py L34-40, L109](https://github.com/3DTopia/LGM/blob/fe8d12cff8c827df7bb77a3c8e8b37408cb6fe4c/core/models.py#L34-L40)

**LaRa (object-level, ECCV 2024)**
- It uses a Gaussian volume: each voxel group holds K Gaussians. The offset is `torch.sigmoid(offset)*2-1.0`, and `centers = group_centers + offset*half_cell_size`, so a Gaussian moves at most ±half a voxel cell — [lightning/network.py L262-269, L425-428](https://github.com/autonomousvision/LaRa/blob/c32ae7704faee3423634ba226eefc4dda644f8f5/lightning/network.py#L262-L269)

**Gamba (object-level, single image, TPAMI)**
- xyz is predicted as a soft classification over 21 bins in [−0.4, 0.4] per axis: `Linear(mlp_dim, 3·21)`, then the bin values are L2-normalized and the coordinates computed as their weighted sum — [core/gamba_models.py L117-137, L168-174](https://github.com/SkyworkAI/Gamba/blob/main/core/gamba_models.py#L117-L174)

**LVSM (ICLR 2025)**
- LVSM has no 3D representation (it renders target views directly through a transformer), so there are no Gaussian centers — [LVSM README](https://github.com/Haian-Jin/LVSM)

### Inferences
- The scene-level LRMs give our experiment the property it needs: **the trainable last layer directly controls depth along the ray**. In DepthSplat, depth comes from a frozen depth network and `gaussian_head` can only shift by ±0.5 px. A 3D loss (Chamfer against SceneSplat GT) can therefore pull GS-LRM-family Gaussians toward surfaces along the viewing direction.
- Off-ray motion stays restricted. GS-LRM, the unofficial port, Long-LRM (released config), released iLRM, tttLRM, BTimer and GRM have no lateral freedom. The iLRM paper allows sub-pixel lateral motion, and Long-LRM++ allows patch-scale motion. Chamfer error perpendicular to rays cannot be removed by the head alone. In practice depth along a ray covers most of the 3D error for pixel-aligned Gaussians.
- Long-LRM's `align_to_pixel=False` branch would turn the same head into a direct, unbounded xyz head. The released checkpoint was trained in ray-aligned mode, though, so switching would discard the learned depth (the 3 channels were trained only through their mean). GRM's ablation suggests direct xyz trains worse from scratch.
- The activation `sigmoid(·) × 500` behaves almost exponentially for typical normalized scene depths (about 1–10 units when cameras are in [−1,1]³). With σ small, `t ≈ 500·e^logit`, so `dt/dlogit ≈ t`. Gradients scale with depth and do not vanish, unlike near/far interpolation with a large range. This is my analysis and has not been tested.

### Gaps
- BTimer's exact τ activation (sigmoid range or not) is not given in the paper. With no code, it cannot be checked.
- GaussianAnything's position parameterization was not researched in depth. The repo describes it as "surfel 3D Gaussian generation through native 3D diffusion" (object-level generative), which makes it out of scope — [GaussianAnything repo](https://github.com/NIRVANALAN/GaussianAnything)
- PF-LRM is a triplane-NeRF, pose-free, object-level model. GS-LRM groups prior LRMs as "triplane NeRF" — [GS-LRM arXiv 2404.19702, Sec. 1](https://arxiv.org/abs/2404.19702). I did not verify a PF-LRM code release (I believe it was never released). It has no Gaussian centers, so it is not applicable.
- I found no "RayZer-like" 3DGS model in this pass.

## Q2. Is there a separate lightweight output head to fine-tune alone, and how big is it?

### Takeaway
Yes, in every GS-LRM-family model. The head is `LayerNorm → one bias-free Linear` per token, which is then unpatchified. That is 0.7–15 M parameters, between 0.4 % and about 5 % of the model, and it is the natural analogue of DepthSplat's `gaussian_head`. GRM uses "separate linear heads" after a heavy transformer upsampler. LGM's last 1×1 conv has only 210 parameters, and the real decoding lives in the U-Net.

### Cited Findings
- GS-LRM: `x = deconv(LN(x), out=12, kernel=8, stride=8)` (pseudo-code), implemented as an einops reshape plus Linear — [GS-LRM arXiv 2404.19702, Alg. 1 and footnote](https://arxiv.org/abs/2404.19702). Head size (derived): 1024 × (12·64) ≈ **0.79 M** parameters, against 300 M total — [GS-LRM 300M params, Sec. 1](https://arxiv.org/abs/2404.19702)
- gs-lrm-unofficial with SH 0: 1024 × (12·64) ≈ **0.79 M** (derived from [encoder_lrm.py L117-121](https://github.com/Sage-PhysicalAI/gs-lrm-unofficial/blob/6fe1104d5fe7176b866b877f3ff798b40849d0d0/src/model/encoder/encoder_lrm.py#L117-L121))
- Long-LRM with SH 3 and patch_out 16 after token merging: 1024 × (59·256) ≈ **15.5 M** (derived from [llrm.py L182, L199-205](https://github.com/arthurhero/Long-LRM/blob/0e89431a964b8a7e2fdec24e3ca5ec74a26dcafc/model/llrm.py#L199-L205) and [7m1t_tm.yaml dim [256,1024], merge at layer 8](https://github.com/arthurhero/Long-LRM/blob/0e89431a964b8a7e2fdec24e3ca5ec74a26dcafc/configs/7m1t_tm.yaml))
- tttLRM with SH 3 and patch 8: 768 × (59·64) ≈ **2.9 M** (derived from [model.py L166-170](https://github.com/cwchenwang/tttLRM/blob/91334c178850b05670373e1256a733025d187911/model/model.py#L166-L170), [dl3dv_full.yaml d=768, sh_degree 3](https://github.com/cwchenwang/tttLRM/blob/91334c178850b05670373e1256a733025d187911/configs/dl3dv_full.yaml))
- iLRM with SH 0 and patch 8: 768 × (14·64) ≈ **0.69 M**, against 171 M (2-view) or 185 M total. The paper reports "a single linear layer". The parameter totals are from [iLRM arXiv 2507.23277, Tab. 1](https://arxiv.org/abs/2507.23277); the head size is derived from [scaler.py](https://github.com/Gynjn/iLRM/blob/9699c3521ade20dd0a7cf99783f620801423aa3a/src/model/encoder/scalable/scaler.py#L161-L171)
- BTimer: "a single linear layer" decoding 8×8×12. With an unknown width (24 ViT blocks), the size is probably about 1024·768 ≈ 0.8 M — [BTimer arXiv 2412.03526, Sec. 3.1](https://arxiv.org/abs/2412.03526) (the width is an assumption)
- GRM: "separate linear heads" after a 4-block transformer upsampler whose channel width starts at 768 and halves per block — [GRM arXiv 2403.14621, Sec. 3.2, Supp. Tab. 1](https://arxiv.org/abs/2403.14621)
- LGM's final layer is `nn.Conv2d(14, 14, kernel_size=1)` (14·14 + 14 = 210 params) with the comment "NOTE: maybe remove it if train again" — [core/models.py L34](https://github.com/3DTopia/LGM/blob/fe8d12cff8c827df7bb77a3c8e8b37408cb6fe4c/core/models.py#L34)

### Inferences
- In GS-LRM-style models, one token covers an 8×8 patch, and the linear head maps each token to all 64 per-pixel depths. A head-only overfit on one scene therefore has enough freedom: 0.7–3 M parameters versus about 1.8 k–11 k tokens. It can reshape depths per pixel, though lateral motion stays impossible.
- If we freeze the transformer and overfit one scene, the transformer output tokens are constant. We can **run the backbone once under `no_grad`, cache the final tokens and train only LN + Linear + rasterizer**. Six views at 256×448 give about 10.7 k tokens × 1024 × 4 B ≈ 44 MB. This removes the backbone's memory and FlashAttention problems from the training loop (my inference; DepthSplat-style hooks become unnecessary).
- To match the DepthSplat experiment exactly ("small trainable head"), the "LN + final Linear" of GS-LRM, iLRM or tttLRM is the closest equivalent. Our head is an equal-sized drop-in that reads the frozen tokens.

### Gaps
- No paper reports the head parameter count. All head sizes above are derived from code shapes.
- No paper reports a head-only fine-tuning experiment.

## Q3. Total params, input views, resolution, training data, losses, object vs scene

### Takeaway
The scene-level options in or near the 20–400 M range are GS-LRM (300 M, RE10K 2-view 256²), iLRM (171/185 M, RE10K 2–8 views 256², DL3DV 6–11 views 256×448, and a 540×960 variant), BTimer (static RE10K/DL3DV/MVImgNet/Objaverse pretraining) and the unofficial GS-LRM (about 300 M). Long-LRM and tttLRM are large-context DL3DV models (32–64 views at 540×960). Pure GS-LRM, iLRM, BTimer and GRM train with a photometric loss only (MSE + perceptual). Long-LRM and tttLRM add a monocular-depth regularizer (DepthAnything/MoGe) and an opacity L1, so they are not strictly photometric-only.

### Cited Findings
- **GS-LRM**: 24 layers, width 1024, 16 heads, MLP 4096, patch 8, about 300 M parameters. Scene model on RE10K: 2 input views + 6 supervision views at 256×256, then fine-tuned at 512. The loss is MSE + 0.5·VGG-19 perceptual (not LPIPS, "more stable"). Trained on 64 A100-40G for 2 days, in bf16 — [GS-LRM arXiv 2404.19702, Sec. 3.2, 4.2, App. A.3](https://arxiv.org/abs/2404.19702). RE10K: 28.10 PSNR — [Tab. 1](https://arxiv.org/abs/2404.19702)
- **gs-lrm-unofficial**: stage 1 only (scene-level, RE10K in pixelSplat format). It reports 28.42 PSNR on a partial eval at 256², 2 context / 4 target views, which is not comparable to the paper — [README](https://github.com/Sage-PhysicalAI/gs-lrm-unofficial)
- **Long-LRM**: 24 blocks {7 Mamba2 + 1 Transformer}×3, dim 256 → 1024 after token merging, patch 8 → 16. Trained on DL3DV-10K with 32 inputs, curriculum 256² → 512² → 960×540. Loss: MSE + 0.5 perceptual + 0.1 opacity L1 + 0.01 DepthAnything disparity (smooth-L1, scale-invariant). The depth loss was added because "the instability comes from the difficulty in optimizing the Gaussian positions" — [Long-LRM arXiv 2410.12781, Sec. 3.4, 4.1](https://arxiv.org/abs/2410.12781). The paper does not give a total parameter count. On RE10K (2-view 256), rendering-only gives 28.54 PSNR versus GS-LRM's 28.10 — [App. D.1, Tab. 10](https://arxiv.org/abs/2410.12781)
- **Long-LRM++**: {1T7M}×3 backbone, dim 768, K = 16 feature Gaussians per token, 5-layer decoder (dim 256). DL3DV with up to 64 views at 960×540. Loss: MSE + perceptual (depth and opacity regularizers removed) — [Long-LRM++ arXiv 2512.10267, Sec. 3.4, 4.1](https://arxiv.org/abs/2512.10267)
- **iLRM**: 12 update layers (cross-attention + self-attention), d = 768, 12 heads, patch 8. **171 M** (2-view full-res) and **185 M** (with token uplifting) parameters. Data: RE10K at 256², DL3DV at 256×448 and 512×960, plus the Long-LRM undistorted 540×960. Loss: MSE + 0.5 perceptual only — [iLRM arXiv 2507.23277, Sec. 3.3, 4, Tab. 1](https://arxiv.org/abs/2507.23277). RE10K 2-view: 28.65 PSNR against DepthSplat's 27.47 (354 M) — [Tab. 1](https://arxiv.org/abs/2507.23277). DL3DV 6-view at 256×448: 25.60 PSNR against DepthSplat's 24.19 — [Tab. 3](https://arxiv.org/abs/2507.23277)
- **tttLRM**: 24 LaCT blocks, d = 768, patch 8. Shares its parameterization with TTT-LVSM and is initialized from it. Scene model on DL3DV with 16–64 views, curriculum 144×256 → 288×512 → 540×960. Loss: MSE + perceptual, plus depth regularization (monocular depth) and opacity in the last stage. Trained on 64 A100-80GB — [tttLRM arXiv 2602.20160, Sec. 3.5, 4.1, Supp. B.1](https://arxiv.org/abs/2602.20160). The paper does not give a parameter count.
- **BTimer**: ViT with 24 blocks, patch 8. Stage 1 static pretraining on Objaverse, RE10K, MVImgNet and DL3DV (390 K samples) at 128² → 256² → 512² with 4 views. Later stages add dynamic data and 12 context views. Loss: MSE + 0.5·LPIPS (RGB only) — [BTimer arXiv 2412.03526, Sec. 3.1, 3.3](https://arxiv.org/abs/2412.03526)
- **GRM**: object-level. ViT encoder (24 layers, width 768, patch 16) plus 4 upsampler blocks. 4 views at 512² from Objaverse. Loss: L2 + 0.5 perceptual + alpha-mask L2 — [GRM arXiv 2403.14621, Sec. 3.3, Supp. Tab. 1](https://arxiv.org/abs/2403.14621)
- **LGM**: object-level, asymmetric U-Net, 4 views at 256² in, output at 512², fovy 49.1, znear 0.5 / zfar 2.5 — [core/options.py](https://github.com/3DTopia/LGM/blob/fe8d12cff8c827df7bb77a3c8e8b37408cb6fe4c/core/options.py). The fp32 checkpoint is 1.66 GB, which suggests about 415 M parameters (derived) — [HF ashawkey/LGM](https://huggingface.co/ashawkey/LGM)
- **LaRa**: object-level Gaussian volume with 2DGS — [LaRa arXiv 2407.04699](https://arxiv.org/abs/2407.04699)
- **Gamba**: object-level, single image, 16,384 Gaussians (`gs_num`), input 512 — [core/options.py](https://github.com/SkyworkAI/Gamba/blob/main/core/options.py)

### Inferences
- For "originally trained photometric-only, scene-level, 20–400 M params", the qualifying models are **GS-LRM** (no weights), **iLRM** (weights available) and **BTimer** (no weights). Long-LRM, Long-LRM++ and tttLRM qualify on scale but were trained with a monocular-depth prior. That partly confounds a "photometric vs photometric + 3D loss" comparison, because their depths already carry a pseudo-3D prior.
- iLRM is the only open model that clearly beats DepthSplat on the same RE10K 2-view and DL3DV 256×448 protocols while being smaller (171–185 M vs 354 M).

### Gaps
- The parameter counts for Long-LRM, tttLRM and BTimer are not reported. Checkpoint file sizes are the only hint: Long-LRM 1.86 GB, tttLRM 1.78 GB ([HF arthurhero/llrm_checkpoints](https://huggingface.co/arthurhero/llrm_checkpoints), [HF chenwang/tttLRM](https://huggingface.co/chenwang/tttLRM)). They may include optimizer state or be fp32/bf16, so I could not derive the parameter count.
- iLRM's checkpoint size of 685 MB ([HF Gynjn/iLRM](https://huggingface.co/Gynjn/iLRM)) matches 171 M fp32 parameters (171 M × 4 B ≈ 684 MB). This is consistent, but my inference.

## Q4. Public code and pretrained checkpoints?

### Takeaway
Open with weights: **iLRM** (RE10K 2-view 256² plus DL3DV 16/32-view 540×960), **Long-LRM** (DL3DV 32-view 960×540, Adobe Research License), **tttLRM** (DL3DV full and AR, Adobe Research License, inference code only), **LGM**, **LaRa** and **Gamba** (object-level), and LVSM (not 3DGS). Code without weights: **gs-lrm-unofficial** (training stage 1 only). Closed: **GS-LRM** (official), **GRM** ("will be released soon" since 2024), **BTimer**, **Long-LRM++** (no release found).

### Cited Findings
- iLRM: "We first release the 2-view RealEstate10K (256x256) checkpoint" (`re10k_2view.ckpt`, 28.65 PSNR). It uses the pixelSplat-preprocessed RE10K — [iLRM README](https://github.com/Gynjn/iLRM). The `wide` branch has DL3DV 960×540 undistorted checkpoints for 16 views (22.91 PSNR) and 32 views (24.30 PSNR) — [iLRM wide branch](https://github.com/Gynjn/iLRM/tree/wide); files `ilrm_undistort_dl3dv{,_16view}.pt` (744 MB each) — [HF Gynjn/iLRM](https://huggingface.co/Gynjn/iLRM)
- Long-LRM: the "self-reimplemented version … verified to match the performance of the original". Weights: DL3DV 32×960×540, plus an aspect-ratio-augmented variant. "Model weights are licensed from Adobe Inc. under the Adobe Research License" — [Long-LRM README](https://github.com/arthurhero/Long-LRM)
- tttLRM: checkpoints `dl3dv_full.pt` and `dl3dv_ar.pt`. "We might not provide training code at this moment". The checkpoints are under the Adobe Research License — [tttLRM README](https://github.com/cwchenwang/tttLRM), [HF chenwang/tttLRM](https://huggingface.co/chenwang/tttLRM)
- GS-LRM: iLRM's Table 1 marks GS-LRM as "closed-source" — [iLRM arXiv 2507.23277, Tab. 1](https://arxiv.org/abs/2507.23277). BTimer had to reproduce GS-LRM "since the original code and weights are not publicly available" — [BTimer arXiv 2412.03526, Sec. 4.3](https://arxiv.org/abs/2412.03526)
- gs-lrm-unofficial: "focusing specifically on the stage 1 training pipeline … We welcome … the community to extend … inference pipeline, and evaluation". There is no checkpoint link in the README — [README](https://github.com/Sage-PhysicalAI/gs-lrm-unofficial)
- GRM: the README says "The code and models will be released soon!" and the repo holds only docs/assets (last push 2024-04) — [justimyhxu/GRM](https://github.com/justimyhxu/GRM)
- BTimer: the search found only the paper and project page, with no code — [project page](https://research.nvidia.com/labs/toronto-ai/bullet-timer/)
- LGM: weights on HF (fp32 and fp16 safetensors) — [HF ashawkey/LGM](https://huggingface.co/ashawkey/LGM). LaRa: a bf16 checkpoint (29.15 PSNR) — [autonomousvision/LaRa README](https://github.com/autonomousvision/LaRa) → [HF apchen/LaRa](https://huggingface.co/apchen/LaRa/tree/main/ckpts)
- LVSM: re-implemented code with original Adobe checkpoints (scene decoder-only and encoder-decoder, 256 and 512) — [LVSM README](https://github.com/Haian-Jin/LVSM), [HF coast01/LVSM](https://huggingface.co/coast01/LVSM)

### Inferences
- The only open, photometric-only, scene-level LRM checkpoint at a DepthSplat-like setting (RE10K 2-view 256²) is iLRM `re10k_2view.ckpt`. Its codebase uses the pixelSplat/MVSplat Hydra layout and data format (`src/dataset/dataset_re10k.py`, `+experiment=re10k`, evaluation index JSON), which is the same as DepthSplat. Porting our eval and data would therefore take little work.
- For DL3DV there is no open LRM checkpoint at 256×448 with 2–6 views. The open DL3DV LRM checkpoints (iLRM-wide, Long-LRM, tttLRM) are all 540×960 with 16–64 views, which is out of distribution for our setting.

### Gaps
- I did not check whether iLRM's promised additional checkpoints (4/8-view RE10K, DL3DV 256×448) have appeared. The README still says "We will upload other checkpoints soon!"
- License compatibility of the Adobe Research License for a course project was not reviewed. It is normally research-only and non-commercial (unverified).

## Q5. GPU memory and feasibility on an 11 GB RTX 2080 Ti (sm_75, no bf16) at 256×448 with 2–6 views

### Takeaway
The main blocker is the attention kernels, not model size. Every open LRM codebase hard-codes xFormers FlashAttention-2 ops (`xops.fmha.flash.FwOp/BwOp`) or `flash_attn`, and these need compute capability ≥ 8.0. We would have to patch attention to PyTorch SDPA (memory-efficient kernel) or a math fallback. After that, inference of a 170–300 M model on 2–6 × 256×448 views (1.8–10.8 k tokens) fits comfortably. A head-only overfit with cached tokens is cheap. Long-LRM additionally needs `mamba_ssm` Triton kernels (sm_75 support unverified), and tttLRM needs `flash_attn` plus sequence-parallel code. Both are poor fits.

### Cited Findings
- FlashAttention-2 supports "Ampere, Ada, or Hopper GPUs (e.g., A100, RTX 3090, RTX 4090, H100)". Turing is served only by a separate project with "a core subset of FlashAttention features" — [Dao-AILab/flash-attention README](https://github.com/Dao-AILab/flash-attention)
- The LVSM README, from the same Adobe lineage of code: "As we used xformers `memory_efficient_attention`, the GPU device compute capability needs > 8.0. Otherwise, it would pop up an error" — [LVSM README](https://github.com/Haian-Jin/LVSM)
- Long-LRM uses `xops.memory_efficient_attention(q, k, v, op=(xops.fmha.flash.FwOp, xops.fmha.flash.BwOp))`, with a built-in `use_flashatt_v2=False` naive-attention fallback — [model/transformer.py L61-73](https://github.com/arthurhero/Long-LRM/blob/0e89431a964b8a7e2fdec24e3ca5ec74a26dcafc/model/transformer.py#L61-L73). The environment pins `mamba-ssm==2.2.2`, `causal-conv1d==1.4.0`, torch 2.1.2 and xformers 0.0.23 — [create_env.sh](https://github.com/arthurhero/Long-LRM/blob/0e89431a964b8a7e2fdec24e3ca5ec74a26dcafc/create_env.sh). Its Mamba2 block imports the Triton kernels `mamba_ssm.ops.triton.ssd_combined` — [model/mamba2.py L14-16](https://github.com/arthurhero/Long-LRM/blob/0e89431a964b8a7e2fdec24e3ca5ec74a26dcafc/model/mamba2.py#L14-L16)
- iLRM hard-codes the flash ops in both cross- and self-attention — [scalable/transformer.py L94, L134](https://github.com/Gynjn/iLRM/blob/9699c3521ade20dd0a7cf99783f620801423aa3a/src/model/encoder/scalable/transformer.py#L94)
- tttLRM's install requires `flash_attn==2.5.9.post1` and xformers, and uses `sp_size` sequence parallelism over GPUs — [tttLRM README](https://github.com/cwchenwang/tttLRM)
- gs-lrm-unofficial recommends xformers 0.0.28.post2. Training "requires a single GPU with 80 GB of VRAM (A100 or H100)" at default batch size, with batch_size=1 as the memory knob — [README](https://github.com/Sage-PhysicalAI/gs-lrm-unofficial)
- Measured inference memory (RTX 4090). iLRM at 6 views 256×448: **1.40 GB**, 0.031 s. DepthSplat at the same setting: 3.55 GB — [iLRM arXiv 2507.23277, Tab. 3](https://arxiv.org/abs/2507.23277). iLRM Gaussian generation at RE10K 4-view half-res: 1.22 GB versus DepthSplat's 2.49 GB, and iLRM trains on a single RTX 4090 at batch 16 — [Tab. 17](https://arxiv.org/abs/2507.23277)
- BTimer inference "requires less than 10 GB memory" (A100; 12 views at 256²) — [BTimer arXiv 2412.03526, Sec. 4.1](https://arxiv.org/abs/2412.03526)
- All official trainings used bf16 mixed precision plus gradient checkpointing (GS-LRM, tttLRM) — [GS-LRM App. A.3](https://arxiv.org/abs/2404.19702), [tttLRM Supp. B.1](https://arxiv.org/abs/2602.20160)

### Inferences
- Token counts are my arithmetic. At 256×448 with patch 8 there are 1,792 tokens per view, so 2 views = 3.6 k and 6 views = 10.8 k. Naive attention at 10.8 k tokens with 16 heads in fp16 needs about 3.7 GB per layer for the score matrix. Inference processes layers sequentially under `no_grad`, so a math fallback is borderline. **PyTorch SDPA's memory-efficient (xformers-cutlass-derived) backend supports sm_75** (I believe so; not re-verified in this pass), which avoids materializing the matrix. Patching the 1–2 attention call sites to `F.scaled_dot_product_attention` is the minimal change.
- Precision: the checkpoints were trained in bf16. On the 2080 Ti, run the frozen backbone in **fp32** (300 M × 4 B = 1.2 GB of weights; about 0.7 GB for iLRM) to avoid fp16 overflow risk in activations trained under bf16. Running it once per scene and caching tokens makes fp32 essentially free. If we need fp16, test the agreement against fp32 first (as with the A2 adapter lesson in CLAUDE.md).
- The head-only overfit costs: cached tokens (about 44 MB), head (≤ 3 M params), rasterizer and LPIPS, plus the GT-3DGS Chamfer. This is comparable to or less than our current A2 head runs, so it is very feasible.
- Long-LRM is risky on sm_75. mamba_ssm's Triton SSD kernels and causal-conv1d CUDA builds for Turing are unverified. It was also trained only with 32 views at 540×960.
- tttLRM is a poor fit: flash_attn 2.x is Ampere-only, it is designed for 16–64 views with sequence parallelism, and the checkpoint is 1.78 GB.

### Gaps
- No source reports any LRM running on a Turing (sm_75) GPU. Feasibility after patching to SDPA is my inference and must be confirmed by a smoke test (`torch.backends.cuda.sdp_kernel` selecting the mem-efficient backend on the 2080 Ti).
- I did not measure how the iLRM RE10K checkpoint behaves at 256×448 (non-square, trained at 256×256). Plücker conditioning should transfer, but LVSM's README warns that other resolutions and aspect ratios need fine-tuning — [LVSM README](https://github.com/Haian-Jin/LVSM). The same caveat probably applies.

## Q6. Suitability verdict for our head-only photometric vs photometric + 3D-loss overfit

### Takeaway
**Best candidate: iLRM (`re10k_2view.ckpt`, 171 M).** It is open, scene-level, trained photometric-only, beats DepthSplat on RE10K and DL3DV, uses DepthSplat's data format and codebase layout, and is small in memory. Its trainable `token_decoder` (LN + Linear, about 0.7 M) outputs depth along the ray via `sigmoid × 500`, so a 3D loss can move centers along rays. Patch attention to SDPA and cache the frozen tokens. **Runner-up: gs-lrm-unofficial**, which follows the GS-LRM paper exactly but has no weights, so we would have to train it ourselves; that is infeasible on 11 GB. Long-LRM, tttLRM and Long-LRM++ are open-weight but mismatched (32–64 views at 540×960, depth-prior losses, Mamba/flash_attn dependencies). LGM, LaRa and Gamba have freer positions but are object-level. GS-LRM (official), GRM and BTimer are closed. LVSM has no Gaussians.

### Cited Findings
- iLRM: the open RE10K 2-view checkpoint, MSE + perceptual only, 171 M, depth-along-ray from the linear decoder — [iLRM README](https://github.com/Gynjn/iLRM), [arXiv 2507.23277 Sec. 3.3, Tab. 1](https://arxiv.org/abs/2507.23277), [scaler.py L161-171](https://github.com/Gynjn/iLRM/blob/9699c3521ade20dd0a7cf99783f620801423aa3a/src/model/encoder/scalable/scaler.py#L161-L171)
- Long-LRM's depth regularizer exists because position optimization is unstable under photometric-only training ("floaters") — [Long-LRM arXiv 2410.12781, Sec. 3.4](https://arxiv.org/abs/2410.12781). BTimer reports that without interpolation supervision the model "generates 3DGS that are positioned too close to the camera with low depth values to cheat the loss" — [BTimer arXiv 2412.03526, Sec. 4.4](https://arxiv.org/abs/2412.03526)
- Long-LRM++ deliberately lets Gaussians leave surfaces: they are "free to distribute anywhere … rather than being constrained to object surfaces", and colors come from a neural decoder — [Long-LRM++ arXiv 2512.10267, Sec. 3.4](https://arxiv.org/abs/2512.10267)
- LGM uses direct xyz clamped to [−1,1] (object box) — [LGM models.py L40](https://github.com/3DTopia/LGM/blob/fe8d12cff8c827df7bb77a3c8e8b37408cb6fe4c/core/models.py#L40). LaRa uses a voxel center ± half a cell — [LaRa network.py L425-428](https://github.com/autonomousvision/LaRa/blob/c32ae7704faee3423634ba226eefc4dda644f8f5/lightning/network.py#L425-L428)

### Inferences
- **Why iLRM fits the research question.** In DepthSplat, Chamfer + opacity + scale losses cannot move centers along the ray, so the "3D loss" arm is crippled by construction. In iLRM, the same lightweight head controls depth, so the two arms differ only in the loss. That isolates the question of whether a 3D loss helps rendering. The remaining asymmetry is that neither model allows lateral motion (iLRM code has no xy offset, unlike its paper). We should report that explicitly.
- **Model-specific caveats for the 3D-loss arm.**
  1. Coordinate frames: iLRM normalizes cameras to an average pose and scales so the largest camera distance is 1 ([Supp. A](https://arxiv.org/abs/2507.23277)). The SceneSplat/DL3DV GT 3DGS must be transformed by the same similarity transform before Chamfer. This matches our "camera-frame pitfalls" memory note.
  2. RE10K has no SceneSplat GT. The checkpoint is RE10K-only, so a DL3DV overfit at 256×448 is out of distribution (RE10K → DL3DV zero-shot was still 29.56 PSNR at 8 views / 256² — [iLRM Tab. 2](https://arxiv.org/abs/2507.23277)).
  3. Pixel-aligned photometric LRMs place Gaussians off-surface ("floaters", "too close to camera"). The 3D-loss arm will therefore likely show a measurable geometry gain, but possibly a photometric drop. That is useful evidence either way.
- **If GS-LRM fidelity is required**, use gs-lrm-unofficial's head definition (near/far interpolation) on top of a different frozen backbone. Without released weights it is not a frozen-backbone experiment.
- **Effort estimate (my inference)**: about 1–2 days. Steps: clone iLRM, patch the 2 attention call sites to SDPA, load the checkpoint in fp32, verify the RE10K 2-view eval reproduces about 28.6 PSNR on a few scenes, cache tokens for the overfit scene, then attach our MSE + LPIPS (+ Chamfer/opacity/scale) training on `token_decoder` only.

### Gaps
- No experiment yet confirms that iLRM's released checkpoint runs on sm_75 after the SDPA patch, or that it reproduces its paper numbers in fp32 on our hardware.
- I did not find iLRM 256×448 DL3DV weights (the paper's Tab. 3 model). If they appear, they would be the ideal DL3DV + SceneSplat candidate.
- I did not survey non-LRM free-position models such as NoPoSplat, AnySplat or other pose-free ViT/DPT direct-xyz heads. Those belong to adjacent research threads.
