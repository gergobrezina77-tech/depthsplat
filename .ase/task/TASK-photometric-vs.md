---
Type:      text/vnd.ase.task
Id:        photometric-vs
Created:   2026-12-13 17:18
Modified:  2026-12-13 18:21
Status:    OPEN
Kind:      CRAFTING
Tags:      grilled:specification, grilled:design, grilled:verification
---

#   TASK: Photometric vs 3D-Supervised DepthSplat Overfit

##  SPECIFICATION (WHAT)

-   [x] DOM: **Research question**: Compare the 3D Gaussians DepthSplat *implicitly* produces when
    overfit with a *photometric-only* loss (run `photo`) against overfitting with an *additional
    direct 3D loss* to ground-truth (GT) 3DGS (run `photo3d`), on *identical* inputs.

-   [/] DOM: **Shared GT scene**: Both runs train on the *same single scene* from SceneSplat-49K
    (SceneSplat++, arXiv `2506.08710`): ~46K optimized 3DGS scenes (gsplat, MCMC, ~1.3M Gaussians
    each). Pick a scene from its *DL3DV-GS* part (HF `ShapeSplats/dl3dv_10k_3dgs_new`, gated
    separately), as DL3DV is a DepthSplat training domain and its real frames and poses exist. Of
    the local DL3DV test scenes, `ff592398...` is in DL3DV-GS (folder `2K`), `0bfdd020...` is not.

-   [x] DOM: **Rendered inputs**: All context and target RGB views are *rendered from the GT 3DGS* at
    known cameras, so images, poses, and the 3D target share *one world frame* and correspond
    exactly. RE10K is *not* used for training, only as a zero-shot sanity check of the pipeline.

-   [x] DOM: **Overfit sample**: The "single image" is *one training sample*: 2 context views + 4
    target views of the scene at `256x448`, trained to convergence. Validation uses held-out
    *novel views* of the same scene *and* a *second* SceneSplat-49K DL3DV scene with zero overlap,
    rendered the same way, so the curves show both novel-view quality and the generalization loss.

-   [x] DOM: **3D loss**: Run `photo3d` adds `lambda_3d * loss_3d` against the GT Gaussians cropped
    to the context-view frustums: Chamfer distance on *centers* plus *opacity* and *scale* losses on
    nearest-neighbour matched pairs. `lambda_3d` is *one fixed value*, set so that `loss_3d` and the
    photometric loss are equal at step 0. Run `photo` uses `lambda_3d = 0`; all else is identical.

-   [/] DOM: **Comparison**: For both runs and the zero-shot model, report target and held-out
    PSNR/SSIM/LPIPS, Chamfer distance and depth L1 to GT (GT depth rendered from the GT 3DGS), the
    Gaussian count, and the predicted Gaussians as `.ply` for side-by-side inspection.

-   [x] IFC: **Entry points**: `python -m thesis_demo.render_gt_views` builds the rendered dataset,
    `python -m thesis_demo.overfit run=photo|photo3d` trains, `python -m thesis_demo.evaluate`
    scores a run. Outputs go to `outputs/<run>/` (`metrics.json`, `gaussians.ply`, checkpoints);
    curves go to W&B. GPU jobs start via `scripts/gpu_job.sh`.

##  DESIGN (HOW)

-   [x] ARC: **Package layout**: New package `thesis_demo/` at the repo root (no top-level `src/`, it
    would shadow upstream). `third_party/depthsplat` stays untouched and is imported by putting it on
    `sys.path` (`import src.model...`). Run configs live in `configs/overfit/`.

-   [x] ARC: **Training loop**: Reuse upstream Lightning: `thesis_demo/model_wrapper.py` subclasses
    upstream `ModelWrapper` (`src/model/model_wrapper.py`) to add `loss_3d` and the GT Gaussians, and
    `thesis_demo/overfit.py` composes the upstream Hydra config (`+experiment=dl3dv`, overrides
    matching the checkpoint), loads
    `pretrained/depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth`, and runs a Lightning
    `Trainer` on a data module serving the one fixed sample. Both runs differ only in `lambda_3d`.

-   [x] ARC: **Trainable scope**: Fine-tune *only* `gaussian_head` (as in Approach 1); encoder and
    depth predictor stay frozen. Hence predicted centers move only via the predicted xy offsets
    (raw channels `1:3`), so `loss_3d` acts mainly through offsets, opacity, and scale. Batch 1,
    *default* `16-mixed` as in Approach 2: `GradScaler` with `init_scale=2**10`, the Gaussian adapter
    and the CUDA rasterizer always in FP32 (11 GB RTX 2080 Ti); `precision=32` stays selectable.

-   [/] IMP: **Scene download**: Fetch one DL3DV-GS scene folder (`<NK>/<dl3dv key>/` with
    `point_cloud/iteration_30000/point_cloud.ply`, `cameras.json`, `exposure.json`) into
    `datasets/scenesplat/<key>/` (gitignored); record the key and source URL in
    `configs/overfit/scene.yaml`.

-   [x] IMP: **GT loader**: `thesis_demo/gt_gaussians.py` reads the 3DGS `.ply` with `plyfile`:
    means, `exp(scale)` + normalized quaternion to covariance, `sigmoid(opacity)`, SH degree 3, and
    converts the SH from the standard 3DGS basis to DepthSplat's e3nn basis for `render_cuda`.

-   [/] IMP: **View rendering**: `thesis_demo/render_gt_views.py` renders RGB + depth at `256x448`
    with upstream `render_cuda` for the training scene and the validation scene, from cameras on
    each scene's DL3DV trajectory (if the 3DGS frame matches the COLMAP frame, else a sampled
    forward path), and stores images, OpenCV camera-to-world extrinsics, normalized intrinsics, and
    near/far in the DepthSplat batch layout.

-   [x] IMP: **3D loss**: `thesis_demo/losses.py` matches predicted Gaussians to a fixed random subset
    (e.g. 200K) of the frustum-cropped GT Gaussians via chunked `torch.cdist` nearest neighbours,
    and sums the symmetric Chamfer on centers with L1 on matched opacity and log-scale; photometric
    loss stays upstream MSE + LPIPS.

-   [x] IMP: **Logging**: *W&B only*, no TensorBoard: Lightning `WandbLogger` with entity `Thesis`
    (default of `wandb.entity`; the user creates the team), project `thesis-demo`, run name = output
    dir name, `wandb.mode=offline` supported. `FelixGreg` is never used.

-   [x] IMP: **Evaluation**: `thesis_demo/evaluate.py` computes PSNR/SSIM/LPIPS on target and
    held-out views plus Chamfer and depth L1 to GT, writes `metrics.json`, and exports the predicted
    Gaussians with upstream `src/model/ply_export.py`.

##  VERIFICATION (WHEN)

-   [ ] REG: **Render fidelity**: Rendering the GT 3DGS at real DL3DV frames of that scene reaches a
    PSNR near the SceneSplat-49K DL3DV average (25.7 dB), proving the `.ply` loading and SH
    conversion.

-   [ ] REG: **FP16 parity**: The step-0 validation of `16-mixed` matches FP32 within 0.1 dB PSNR on
    both scenes. The draft smoke run showed 5.9 dB (`16-mixed`) vs 13.4 dB (FP32) on the second
    DL3DV scene even with an FP32 adapter: locate the diverging encoder stage by comparing FP16 and
    FP32 stage outputs on that scene, and fix it there.

-   [ ] REG: **Zero-shot baseline**: The pretrained model on the rendered context views gives
    plausible depth (depth L1 to GT logged before training); one RE10K test sample reproduces its
    known PSNR through the same code path.

-   [x] REG: **Unit tests**: `poetry run python -m pytest tests/` covers quaternion/scale to
    covariance, the SH basis conversion round trip, and Chamfer on toy point sets.

-   [ ] CON: **Runs complete**: Runs `photo` and `photo3d` finish under the GPU `flock`, training
    loss converges, training and held-out curves are in the W&B project, and each `outputs/<run>/`
    holds `metrics.json` and `gaussians.ply`.

-   [ ] CON: **Comparison table**: One *descriptive* table (zero-shot, `photo`, `photo3d`) with
    photometric metrics, Chamfer, depth L1, and Gaussian count on the training and the validation
    scene, plus side-by-side `.ply` views; no pass/fail threshold.

---
Type:      text/x-diff; charset=utf-8; kind="draft"
Desc:      base 44b304db0150b9bf1c4cfd84a55b2b5fcee8333d
Created:   2026-12-13 18:21
Modified:  2026-12-13 18:21
Data:      |4+
    diff --git a/configs/overfit/default.yaml b/configs/overfit/default.yaml
    new file mode 100644
    index 0000000..119b1e0
    --- /dev/null
    +++ b/configs/overfit/default.yaml
    @@ -0,0 +1,36 @@
    +# python -m thesis_demo.overfit run=photo|photo3d [key=value ...]; scene paths come from scene.yaml.
    +run: photo  # photo: photometric loss only, photo3d: + lambda_3d * loss_3d
    +output_dir: null  # default outputs/<run>
    +pretrained: pretrained/depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth
    +
    +# Upstream Hydra overrides matching the checkpoint (README, base re10kdl3dv model).
    +upstream_overrides:
    +  - dataset.image_shape=[256,448]
    +  - model.encoder.num_scales=2
    +  - model.encoder.upsample_factor=4
    +  - model.encoder.lowest_feature_resolution=8
    +  - model.encoder.monodepth_vit_type=vitb
    +  - model.encoder.gaussian_adapter.gaussian_scale_max=0.1
    +  - model.encoder.supervise_intermediate_depth=false
    +  - model.encoder.return_depth=true
    +
    +seed: 111123
    +max_steps: 2000
    +val_every_n_steps: 100
    +lr: 2.e-4  # gaussian_head only, OneCycle as upstream
    +precision: 16-mixed  # 16-mixed (as Approach 2) | 32; adapter and rasterizer always run in FP32
    +
    +loss3d:
    +  lambda_3d: auto  # auto: equal to the photometric loss at step 0
    +  num_gt_samples: 100000
    +  visibility_tol: 0.05
    +  chunk: 1024
    +
    +eval:
    +  ckpt: null  # null evaluates the pretrained (zero-shot) model
    +  num_gt_samples: 200000
    +
    +wandb:
    +  entity: Thesis  # thesis W&B team, never FelixGreg
    +  project: thesis-demo
    +  mode: online  # online | offline | disabled
    diff --git a/configs/overfit/render.yaml b/configs/overfit/render.yaml
    new file mode 100644
    index 0000000..9d42a2f
    --- /dev/null
    +++ b/configs/overfit/render.yaml
    @@ -0,0 +1,12 @@
    +# python -m thesis_demo.render_gt_views gt_ply=... chunk=... scene_key=... out=... context=[..] target=[..] heldout=[..]
    +gt_ply: ???
    +chunk: ???  # DepthSplat-format DL3DV .torch chunk holding scene_key
    +scene_key: ???
    +out: ???
    +context: ???  # frame indices, 2 views
    +target: ???  # 4 views
    +heldout: ???  # novel views, disjoint from context and target
    +image_shape: [256, 448]
    +near: 0.5  # upstream DL3DV near/far
    +far: 200.0
    +sh_degree: 2  # stock rasterizer limit; GT degree 3 is dropped
    diff --git a/configs/overfit/scene.yaml b/configs/overfit/scene.yaml
    new file mode 100644
    index 0000000..2d005a9
    --- /dev/null
    +++ b/configs/overfit/scene.yaml
    @@ -0,0 +1,11 @@
    +# GT 3DGS from the DL3DV-GS part of SceneSplat-49K (gated, request access first):
    +#   https://huggingface.co/datasets/ShapeSplats/dl3dv_10k_3dgs_new  (<NK>/<dl3dv key>/point_cloud/iteration_30000/point_cloud.ply)
    +# The key must also exist in the DepthSplat-format DL3DV chunks, which provide cameras and real frames.
    +train:
    +  scene_key: ff592398657b3dfe94153332861985194a3e3c9d199c4a3a27a0ce4038e81ade  # DL3DV-GS 2K, local test chunk 000001
    +  gt_ply: datasets/scenesplat/ff592398657b3dfe94153332861985194a3e3c9d199c4a3a27a0ce4038e81ade/point_cloud/iteration_30000/point_cloud.ply
    +  rendered: datasets/rendered/train.pt
    +val:
    +  scene_key: ???  # second DL3DV-GS scene with local chunk frames, disjoint from train
    +  gt_ply: datasets/scenesplat/val/point_cloud/iteration_30000/point_cloud.ply
    +  rendered: datasets/rendered/val.pt
    diff --git a/tests/test_gt_gaussians.py b/tests/test_gt_gaussians.py
    new file mode 100644
    index 0000000..d0dbbde
    --- /dev/null
    +++ b/tests/test_gt_gaussians.py
    @@ -0,0 +1,52 @@
    +import math
    +
    +import numpy as np
    +import torch
    +from plyfile import PlyData, PlyElement
    +
    +from thesis_demo.gt_gaussians import covariances, load_ply, render_harmonics, visible_mask
    +
    +
    +def write_ply(path, rot_wxyz):
    +    n = len(rot_wxyz)
    +    names = ["x", "y", "z"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
    +    names += ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    +    data = np.zeros(n, dtype=[(name, "f4") for name in names])
    +    for i, q in enumerate(rot_wxyz):
    +        data["x"][i], data["y"][i], data["z"][i] = i, 0.0, 1.0
    +        for c in range(3):
    +            data[f"f_dc_{c}"][i] = 100 + c
    +        for j in range(45):
    +            data[f"f_rest_{j}"][i] = j
    +        data["opacity"][i] = 0.0
    +        for k, s in enumerate((1.0, 2.0, 3.0)):
    +            data[f"scale_{k}"][i] = math.log(s)
    +        for k in range(4):
    +            data[f"rot_{k}"][i] = q[k]
    +    PlyData([PlyElement.describe(data, "vertex")]).write(str(path))
    +
    +
    +def test_load_ply(tmp_path):
    +    c = math.cos(math.pi / 4)
    +    write_ply(tmp_path / "gt.ply", [(1, 0, 0, 0), (c, 0, 0, c)])
    +    gt = load_ply(tmp_path / "gt.ply")
    +    assert gt.harmonics.shape == (2, 3, 16)
    +    assert torch.allclose(gt.harmonics[0, :, 0], torch.tensor([100.0, 101.0, 102.0]))
    +
    +    # f_rest is channel-major: channel c holds f_rest_{15c} .. f_rest_{15c+14}.
    +    assert torch.allclose(gt.harmonics[0, 2, 1:], torch.arange(30, 45, dtype=torch.float32))
    +    assert torch.allclose(gt.opacities, torch.full((2,), 0.5))
    +    cov = covariances(gt)
    +    assert torch.allclose(cov[0], torch.diag(torch.tensor([1.0, 4.0, 9.0])), atol=1e-5)
    +
    +    # 90 degrees about z swaps the x and y axis lengths.
    +    assert torch.allclose(cov[1], torch.diag(torch.tensor([4.0, 1.0, 9.0])), atol=1e-5)
    +    assert render_harmonics(gt).shape == (2, 3, 9)
    +
    +
    +def test_visible_mask():
    +    means = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 3.0], [0.0, 0.0, -1.0], [5.0, 0.0, 1.0]])
    +    k = torch.tensor([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    +    depth = torch.full((1, 8, 8), 2.0)
    +    mask = visible_mask(means, torch.eye(4)[None], k[None], depth)
    +    assert mask.tolist() == [True, False, False, False]
    diff --git a/tests/test_losses.py b/tests/test_losses.py
    new file mode 100644
    index 0000000..f533478
    --- /dev/null
    +++ b/tests/test_losses.py
    @@ -0,0 +1,39 @@
    +import math
    +
    +import torch
    +
    +from thesis_demo.losses import Loss3D, chamfer, mean_log_scale, nearest_neighbors
    +
    +
    +def test_nearest_neighbors_matches_brute_force():
    +    query, ref = torch.randn(50, 3), torch.randn(70, 3)
    +    expected = torch.cdist(query, ref).argmin(dim=-1)
    +    assert torch.equal(nearest_neighbors(query, ref, chunk=7), expected)
    +
    +
    +def test_chamfer():
    +    gt = torch.arange(10, dtype=torch.float32)[:, None] * torch.tensor([[10.0, 0.0, 0.0]])
    +    loss, idx = chamfer(gt.clone(), gt)
    +    assert loss.item() == 0.0
    +    assert torch.equal(idx, torch.arange(10))
    +    loss, _ = chamfer(gt + torch.tensor([0.0, 0.5, 0.0]), gt)
    +    assert math.isclose(loss.item(), 2 * 0.25, rel_tol=1e-6)
    +
    +
    +def test_mean_log_scale():
    +    cov = torch.diag(torch.tensor([1.0, 4.0, 9.0]))[None]
    +    assert math.isclose(mean_log_scale(cov).item(), math.log(6.0) / 3, rel_tol=1e-6)
    +
    +
    +def test_loss3d_terms_and_isotropic_gradient():
    +    gt_means = torch.randn(20, 3) * 10
    +    loss = Loss3D(gt_means, torch.full((20, 3), 0.5), torch.full((20,), 0.8), chunk=8)
    +
    +    # Isotropic predicted covariances must still give finite gradients.
    +    cov = (torch.eye(3) * 0.25).expand(20, 3, 3).clone().requires_grad_()
    +    terms = loss(gt_means.clone(), cov, torch.full((20,), 0.3))
    +    assert terms["chamfer"].item() == 0.0
    +    assert math.isclose(terms["opacity"].item(), 0.5, rel_tol=1e-5)
    +    assert math.isclose(terms["scale"].item(), 0.0, abs_tol=1e-6)
    +    (terms["total"] + mean_log_scale(cov).sum()).backward()
    +    assert torch.isfinite(cov.grad).all()
    diff --git a/tests/test_sh.py b/tests/test_sh.py
    new file mode 100644
    index 0000000..17cc00b
    --- /dev/null
    +++ b/tests/test_sh.py
    @@ -0,0 +1,25 @@
    +import pytest
    +import torch
    +
    +from thesis_demo.sh import e3nn_to_standard_sh, standard_to_e3nn_sh
    +
    +
    +@pytest.mark.parametrize("d_sh", [1, 4, 9])
    +def test_round_trip(d_sh):
    +    sh = torch.randn(5, 3, d_sh, dtype=torch.float64)
    +    assert torch.allclose(e3nn_to_standard_sh(standard_to_e3nn_sh(sh)), sh, atol=1e-12)
    +    assert torch.allclose(standard_to_e3nn_sh(e3nn_to_standard_sh(sh)), sh, atol=1e-12)
    +
    +
    +def test_degree_one_permutation():
    +    # e3nn coefficient 1 is the standard coefficient 3 (A2 mask_render mapping).
    +    e3nn = torch.zeros(1, 3, 4)
    +    e3nn[..., 1] = 1.0
    +    expected = torch.zeros(1, 3, 4)
    +    expected[..., 3] = 1.0
    +    assert torch.equal(e3nn_to_standard_sh(e3nn), expected)
    +
    +
    +def test_degree_three_rejected():
    +    with pytest.raises(ValueError):
    +        standard_to_e3nn_sh(torch.zeros(1, 3, 16))
    diff --git a/thesis_demo/__init__.py b/thesis_demo/__init__.py
    new file mode 100644
    index 0000000..713b56a
    --- /dev/null
    +++ b/thesis_demo/__init__.py
    @@ -0,0 +1,9 @@
    +import sys
    +from pathlib import Path
    +
    +REPO_ROOT = Path(__file__).resolve().parents[1]
    +UPSTREAM_ROOT = REPO_ROOT / "third_party" / "depthsplat"
    +
    +# Upstream DepthSplat is imported as the package `src` from the pinned submodule.
    +if str(UPSTREAM_ROOT) not in sys.path:
    +    sys.path.insert(0, str(UPSTREAM_ROOT))
    diff --git a/thesis_demo/data.py b/thesis_demo/data.py
    new file mode 100644
    index 0000000..b25830f
    --- /dev/null
    +++ b/thesis_demo/data.py
    @@ -0,0 +1,76 @@
    +from pathlib import Path
    +
    +import torch
    +from pytorch_lightning import LightningDataModule
    +from torch.utils.data import DataLoader, Dataset
    +
    +from .gt_gaussians import GTGaussians, visible_mask
    +
    +# Validation loaders, in order: held-out views of the training scene, the disjoint scene.
    +VAL_TAGS = ("heldout", "valscene")
    +
    +
    +class RenderedScene:
    +    # One scene as written by `render_gt_views`: GT renders, GT depths, and cameras.
    +    def __init__(self, path: Path) -> None:
    +        self.data = torch.load(path)
    +        self.name = self.data["scene"]
    +        self.split = self.data["split"]
    +
    +    def views(self, positions: list[int]) -> dict:
    +        d = self.data
    +        n = len(positions)
    +        return {
    +            "extrinsics": d["extrinsics"][positions],
    +            "intrinsics": d["intrinsics"][positions],
    +            "image": d["images"][positions],
    +            "depth": d["depths"][positions],
    +            "near": torch.full((n,), d["near"]),
    +            "far": torch.full((n,), d["far"]),
    +            "index": d["index"][positions],
    +        }
    +
    +    def example(self, target: str) -> dict:
    +        return {"context": self.views(self.split["context"]), "target": self.views(self.split[target]), "scene": self.name}
    +
    +    def observed_gt(self, gt: GTGaussians, tol: float, num_samples: int, seed: int = 0) -> GTGaussians:
    +        # GT Gaussians seen by the context views, randomly subsampled with a fixed seed.
    +        ctx = self.views(self.split["context"])
    +        observed = gt.subset(visible_mask(gt.means, ctx["extrinsics"], ctx["intrinsics"], ctx["depth"], tol))
    +        n = observed.means.shape[0]
    +        if n > num_samples:
    +            idx = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:num_samples]
    +            observed = observed.subset(idx)
    +        return observed
    +
    +
    +class FixedExample(Dataset):
    +    # The same example `length` times: one overfit sample per training step.
    +    def __init__(self, example: dict, length: int) -> None:
    +        self.example = example
    +        self.length = length
    +
    +    def __len__(self) -> int:
    +        return self.length
    +
    +    def __getitem__(self, index: int) -> dict:
    +        return self.example
    +
    +
    +class OverfitDataModule(LightningDataModule):
    +    def __init__(self, train_path: Path, val_path: Path, max_steps: int) -> None:
    +        super().__init__()
    +        self.train_scene = RenderedScene(train_path)
    +        self.val_scene = RenderedScene(val_path)
    +        if self.train_scene.name == self.val_scene.name:
    +            raise ValueError("validation scene must differ from the training scene")
    +        self.max_steps = max_steps
    +
    +    def train_dataloader(self) -> DataLoader:
    +        return DataLoader(FixedExample(self.train_scene.example("target"), self.max_steps), batch_size=1)
    +
    +    def val_dataloader(self) -> list[DataLoader]:
    +        val_scene = self.val_scene.example("target")
    +        val_scene["target"] = self.val_scene.views(self.val_scene.split["target"] + self.val_scene.split["heldout"])
    +        examples = (self.train_scene.example("heldout"), val_scene)
    +        return [DataLoader(FixedExample(e, 1), batch_size=1) for e in examples]
    diff --git a/thesis_demo/download_scene.py b/thesis_demo/download_scene.py
    new file mode 100644
    index 0000000..b546d96
    --- /dev/null
    +++ b/thesis_demo/download_scene.py
    @@ -0,0 +1,45 @@
    +"""Download one DL3DV-GS scene folder (SceneSplat-49K) into `datasets/scenesplat/<key>/`.
    +
    +    python -m thesis_demo.download_scene <NK> <dl3dv key>      e.g. 2K ff592398...
    +
    +Needs a Hugging Face token with access to the gated dataset (`HF_TOKEN` or the
    +`~/.cache/huggingface/token` file written by `huggingface-cli login`).
    +"""
    +import json
    +import os
    +import sys
    +import urllib.request
    +from pathlib import Path
    +
    +from . import REPO_ROOT
    +
    +REPO = "ShapeSplats/dl3dv_10k_3dgs_new"
    +
    +
    +def _token() -> str:
    +    token = os.environ.get("HF_TOKEN")
    +    if token:
    +        return token
    +    return (Path.home() / ".cache" / "huggingface" / "token").read_text().strip()
    +
    +
    +def _get(url: str, token: str):
    +    return urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"}))
    +
    +
    +def main() -> None:
    +    folder, key = sys.argv[1], sys.argv[2]
    +    token = _token()
    +    tree = f"https://huggingface.co/api/datasets/{REPO}/tree/main/{folder}/{key}?recursive=true"
    +    files = [f["path"] for f in json.load(_get(tree, token)) if f["type"] == "file"]
    +    for path in files:
    +        out = REPO_ROOT / "datasets" / "scenesplat" / key / Path(path).relative_to(f"{folder}/{key}")
    +        out.parent.mkdir(parents=True, exist_ok=True)
    +        with _get(f"https://huggingface.co/datasets/{REPO}/resolve/main/{path}", token) as r, open(out, "wb") as f:
    +            while chunk := r.read(1 << 20):
    +                f.write(chunk)
    +        print(f"{out} ({out.stat().st_size / 2**20:.1f} MiB)")
    +
    +
    +if __name__ == "__main__":
    +    main()
    diff --git a/thesis_demo/evaluate.py b/thesis_demo/evaluate.py
    new file mode 100644
    index 0000000..152145c
    --- /dev/null
    +++ b/thesis_demo/evaluate.py
    @@ -0,0 +1,89 @@
    +"""Score a run (or the zero-shot model) on the training and the validation scene.
    +
    +    python -m thesis_demo.evaluate run=photo|photo3d eval.ckpt=outputs/<run>/checkpoints/last.ckpt
    +    python -m thesis_demo.evaluate output_dir=outputs/zeroshot   (eval.ckpt=null: pretrained model)
    +"""
    +import json
    +from pathlib import Path
    +
    +import numpy as np
    +import torch
    +from jaxtyping import Float
    +from lightning_fabric.utilities.apply_func import move_data_to_device
    +from plyfile import PlyData, PlyElement
    +from scipy.spatial.transform import Rotation
    +from torch import Tensor
    +from torch.utils.data import default_collate
    +
    +from . import REPO_ROOT
    +from .data import RenderedScene
    +from .gt_gaussians import load_ply
    +from .losses import chamfer
    +from .model_wrapper import build_model, evaluate_batch, load_cfg, load_head
    +from .sh import e3nn_to_standard_sh
    +from src.model.ply_export import construct_list_of_attributes
    +from src.model.types import Gaussians
    +
    +
    +def export_ply(g: Gaussians, path: Path) -> None:
    +    # World-space export from the covariances, as the upstream exporter assumes a single
    +    # camera frame; SH goes back from the rasterizer's e3nn basis to the standard one.
    +    means = g.means[0].float()
    +    eigvals, eigvecs = torch.linalg.eigh(g.covariances[0].double())
    +    eigvecs[torch.det(eigvecs) < 0, :, 0] *= -1
    +    xyzw = Rotation.from_matrix(eigvecs.cpu().numpy()).as_quat()
    +    wxyz = np.concatenate([xyzw[:, 3:], xyzw[:, :3]], axis=-1)
    +    log_scales = eigvals.clamp(min=1e-20).sqrt().log().float()
    +    sh = e3nn_to_standard_sh(g.harmonics[0].float())
    +    rest = sh[..., 1:].reshape(sh.shape[0], -1)
    +    opacity_logit = torch.logit(g.opacities[0].float().clamp(1e-6, 1 - 1e-6))[:, None]
    +    columns = (means, torch.zeros_like(means), sh[..., 0], rest, opacity_logit, log_scales)
    +    columns = np.concatenate([c.detach().cpu().numpy() for c in columns] + [wxyz], axis=1).astype(np.float32)
    +    elements = np.empty(columns.shape[0], dtype=[(a, "f4") for a in construct_list_of_attributes(rest.shape[1])])
    +    elements[:] = list(map(tuple, columns))
    +    path.parent.mkdir(parents=True, exist_ok=True)
    +    PlyData([PlyElement.describe(elements, "vertex")]).write(str(path))
    +
    +
    +@torch.no_grad()
    +def chamfer_to_gt(g: Gaussians, gt_means: Float[Tensor, "m 3"]) -> float:
    +    loss, _ = chamfer(g.means[0].float(), gt_means.to(g.means.device))
    +    return loss.item()
    +
    +
    +def main() -> None:
    +    cfg = load_cfg()
    +    name = cfg.run if cfg.eval.ckpt is not None else "zeroshot"
    +    output_dir = REPO_ROOT / (cfg.output_dir or f"outputs/{name}")
    +    wrapper = build_model(cfg)
    +    if cfg.eval.ckpt is not None:
    +        load_head(wrapper, REPO_ROOT / cfg.eval.ckpt)
    +    wrapper.cuda().eval()
    +
    +    results = {"model": name, "ckpt": cfg.eval.ckpt, "scenes": {}}
    +    for role in ("train", "val"):
    +        scene_cfg = cfg.scene[role]
    +        scene = RenderedScene(REPO_ROOT / scene_cfg.rendered)
    +        gt = scene.observed_gt(load_ply(REPO_ROOT / scene_cfg.gt_ply), cfg.loss3d.visibility_tol, cfg.eval.num_gt_samples)
    +        per_split = {}
    +        for split in ("target", "heldout"):
    +            batch = move_data_to_device(default_collate([scene.example(split)]), "cuda")
    +            per_split[split], g, _ = evaluate_batch(wrapper, batch)
    +
    +        # The Gaussians depend on the context views only, so both splits share them.
    +        results["scenes"][role] = {
    +            "scene": scene.name,
    +            "num_gaussians": int(g.means.shape[1]),
    +            "num_gt_gaussians_observed": int(gt.means.shape[0]),
    +            "chamfer": chamfer_to_gt(g, gt.means),
    +            **per_split,
    +        }
    +        export_ply(g, output_dir / ("gaussians.ply" if role == "train" else "gaussians_val.ply"))
    +
    +    output_dir.mkdir(parents=True, exist_ok=True)
    +    (output_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    +    print(json.dumps(results, indent=2))
    +
    +
    +if __name__ == "__main__":
    +    main()
    diff --git a/thesis_demo/gt_gaussians.py b/thesis_demo/gt_gaussians.py
    new file mode 100644
    index 0000000..b21a462
    --- /dev/null
    +++ b/thesis_demo/gt_gaussians.py
    @@ -0,0 +1,94 @@
    +from dataclasses import dataclass
    +from pathlib import Path
    +
    +import numpy as np
    +import torch
    +from jaxtyping import Bool, Float
    +from plyfile import PlyData
    +from torch import Tensor
    +
    +from . import UPSTREAM_ROOT  # noqa: F401  (puts upstream `src` on sys.path)
    +from src.model.encoder.common.gaussians import build_covariance
    +from .sh import standard_to_e3nn_sh
    +
    +
    +@dataclass
    +class GTGaussians:
    +    means: Float[Tensor, "gaussian 3"]
    +    scales: Float[Tensor, "gaussian 3"]  # activated, world units
    +    rotations_xyzw: Float[Tensor, "gaussian 4"]  # normalized, scipy order as upstream
    +    opacities: Float[Tensor, " gaussian"]  # activated, in [0, 1]
    +    harmonics: Float[Tensor, "gaussian 3 d_sh"]  # standard 3DGS basis
    +
    +    def subset(self, mask: Tensor) -> "GTGaussians":
    +        return GTGaussians(
    +            self.means[mask], self.scales[mask], self.rotations_xyzw[mask],
    +            self.opacities[mask], self.harmonics[mask],
    +        )
    +
    +    def to(self, device: torch.device | str) -> "GTGaussians":
    +        return GTGaussians(
    +            self.means.to(device), self.scales.to(device), self.rotations_xyzw.to(device),
    +            self.opacities.to(device), self.harmonics.to(device),
    +        )
    +
    +
    +def load_ply(path: Path) -> GTGaussians:
    +    # Standard 3DGS .ply: log scales, logit opacity, wxyz quaternion, channel-major f_rest.
    +    v = PlyData.read(str(path))["vertex"]
    +    names = v.data.dtype.names
    +
    +    def column(name: str) -> np.ndarray:
    +        return np.asarray(v[name], dtype=np.float32)
    +
    +    means = np.stack([column("x"), column("y"), column("z")], axis=-1)
    +    dc = np.stack([column(f"f_dc_{c}") for c in range(3)], axis=-1)[..., None]
    +    n_rest = sum(1 for n in names if n.startswith("f_rest_"))
    +    if n_rest % 3 != 0:
    +        raise ValueError(f"{path}: f_rest count {n_rest} is not divisible by 3")
    +    rest = np.stack([column(f"f_rest_{i}") for i in range(n_rest)], axis=-1)
    +    rest = rest.reshape(-1, 3, n_rest // 3)
    +    harmonics = np.concatenate([dc, rest], axis=-1)
    +    scales = np.exp(np.stack([column(f"scale_{i}") for i in range(3)], axis=-1))
    +    wxyz = np.stack([column(f"rot_{i}") for i in range(4)], axis=-1)
    +    xyzw = np.concatenate([wxyz[:, 1:], wxyz[:, :1]], axis=-1)
    +    xyzw = xyzw / np.linalg.norm(xyzw, axis=-1, keepdims=True)
    +    opacities = 1.0 / (1.0 + np.exp(-column("opacity")))
    +    return GTGaussians(
    +        torch.from_numpy(means), torch.from_numpy(scales), torch.from_numpy(xyzw),
    +        torch.from_numpy(opacities), torch.from_numpy(harmonics),
    +    )
    +
    +
    +def covariances(gt: GTGaussians) -> Float[Tensor, "gaussian 3 3"]:
    +    return build_covariance(gt.scales, gt.rotations_xyzw)
    +
    +
    +def render_harmonics(gt: GTGaussians, sh_degree: int = 2) -> Float[Tensor, "gaussian 3 d_sh"]:
    +    # The stock rasterizer takes e3nn-basis SH up to degree 2, so higher degrees are dropped.
    +    d_sh = (sh_degree + 1) ** 2
    +    if gt.harmonics.shape[-1] < d_sh:
    +        raise ValueError(f"GT has fewer SH coefficients than degree {sh_degree} needs")
    +    return standard_to_e3nn_sh(gt.harmonics[..., :d_sh])
    +
    +
    +def visible_mask(
    +    means: Float[Tensor, "gaussian 3"],
    +    extrinsics: Float[Tensor, "view 4 4"],
    +    intrinsics: Float[Tensor, "view 3 3"],
    +    depths: Float[Tensor, "view height width"],
    +    rel_tol: float = 0.05,
    +) -> Bool[Tensor, " gaussian"]:
    +    # A GT Gaussian counts as observed if a view sees it in front of its rendered GT depth.
    +    h, w = depths.shape[-2:]
    +    mask = torch.zeros(means.shape[0], dtype=torch.bool, device=means.device)
    +    for c2w, k, depth in zip(extrinsics, intrinsics, depths):
    +        w2c = c2w.inverse()
    +        cam = means @ w2c[:3, :3].T + w2c[:3, 3]
    +        z = cam[:, 2]
    +        uv = (cam @ k.T)[:, :2] / z.clamp(min=1e-8)[:, None]
    +        inside = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < 1) & (uv[:, 1] >= 0) & (uv[:, 1] < 1)
    +        col = (uv[:, 0] * w).long().clamp(0, w - 1)
    +        row = (uv[:, 1] * h).long().clamp(0, h - 1)
    +        mask |= inside & (z <= depth[row, col] * (1.0 + rel_tol))
    +    return mask
    diff --git a/thesis_demo/losses.py b/thesis_demo/losses.py
    new file mode 100644
    index 0000000..66b6668
    --- /dev/null
    +++ b/thesis_demo/losses.py
    @@ -0,0 +1,66 @@
    +import torch
    +from jaxtyping import Float, Int64
    +from torch import Tensor, nn
    +
    +
    +@torch.no_grad()
    +def nearest_neighbors(
    +    query: Float[Tensor, "n 3"],
    +    ref: Float[Tensor, "m 3"],
    +    chunk: int = 1024,
    +) -> Int64[Tensor, " n"]:
    +    # Brute-force NN in chunks: memory is chunk x m distances, no gradient is kept.
    +    return torch.cat([torch.cdist(q, ref).argmin(dim=-1) for q in query.split(chunk)])
    +
    +
    +def chamfer(
    +    pred: Float[Tensor, "n 3"],
    +    gt: Float[Tensor, "m 3"],
    +    chunk: int = 1024,
    +) -> tuple[Float[Tensor, ""], Int64[Tensor, " n"]]:
    +    # Symmetric Chamfer (mean squared distance in both directions); NN indices are found
    +    # without gradient and the distances of the matched pairs are recomputed with it.
    +    pred_to_gt = nearest_neighbors(pred, gt, chunk)
    +    gt_to_pred = nearest_neighbors(gt, pred, chunk)
    +    loss = ((pred - gt[pred_to_gt]) ** 2).sum(-1).mean() + ((gt - pred[gt_to_pred]) ** 2).sum(-1).mean()
    +    return loss, pred_to_gt
    +
    +
    +def mean_log_scale(covariances: Float[Tensor, "*batch 3 3"]) -> Float[Tensor, " *batch"]:
    +    # Log of the geometric-mean axis length, log(det(cov)) / 6; avoids eigen-decomposition,
    +    # whose gradient is unstable for the near-isotropic Gaussians DepthSplat predicts.
    +    logdet = torch.linalg.slogdet(covariances.double()).logabsdet
    +    return (logdet.clamp(min=-200.0) / 6.0).to(covariances.dtype)
    +
    +
    +class Loss3D(nn.Module):
    +    # Direct 3D loss against a fixed GT Gaussian set (one overfit scene).
    +    def __init__(
    +        self,
    +        gt_means: Float[Tensor, "m 3"],
    +        gt_scales: Float[Tensor, "m 3"],
    +        gt_opacities: Float[Tensor, " m"],
    +        chunk: int = 1024,
    +    ) -> None:
    +        super().__init__()
    +        self.register_buffer("gt_means", gt_means.float())
    +        self.register_buffer("gt_log_scales", gt_scales.float().log().mean(dim=-1))
    +        self.register_buffer("gt_opacities", gt_opacities.float())
    +        self.chunk = chunk
    +
    +    def forward(
    +        self,
    +        means: Float[Tensor, "n 3"],
    +        covariances: Float[Tensor, "n 3 3"],
    +        opacities: Float[Tensor, " n"],
    +    ) -> dict[str, Float[Tensor, ""]]:
    +        means, covariances, opacities = means.float(), covariances.float(), opacities.float()
    +        loss_chamfer, idx = chamfer(means, self.gt_means, self.chunk)
    +        loss_opacity = (opacities - self.gt_opacities[idx]).abs().mean()
    +        loss_scale = (mean_log_scale(covariances) - self.gt_log_scales[idx]).abs().mean()
    +        return {
    +            "chamfer": loss_chamfer,
    +            "opacity": loss_opacity,
    +            "scale": loss_scale,
    +            "total": loss_chamfer + loss_opacity + loss_scale,
    +        }
    diff --git a/thesis_demo/model_wrapper.py b/thesis_demo/model_wrapper.py
    new file mode 100644
    index 0000000..a1ee916
    --- /dev/null
    +++ b/thesis_demo/model_wrapper.py
    @@ -0,0 +1,182 @@
    +from pathlib import Path
    +
    +import torch
    +from hydra import compose, initialize_config_dir
    +from omegaconf import DictConfig, OmegaConf
    +from torch import Tensor, nn
    +
    +from . import REPO_ROOT, UPSTREAM_ROOT
    +from .data import VAL_TAGS
    +from .losses import Loss3D
    +from src.config import RootCfg, load_typed_root_config
    +from src.evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
    +from src.global_cfg import set_cfg
    +from src.loss import get_losses
    +from src.model.decoder import get_decoder
    +from src.model.encoder import get_encoder
    +from src.model.model_wrapper import ModelWrapper
    +from src.model.types import Gaussians
    +
    +TRAINABLE = "encoder.gaussian_head."
    +
    +
    +def load_cfg(cli: list[str] | None = None) -> DictConfig:
    +    # configs/overfit/default.yaml + scene.yaml (under `scene`) + `key=value` overrides.
    +    root = REPO_ROOT / "configs" / "overfit"
    +    cfg = OmegaConf.merge(
    +        OmegaConf.load(root / "default.yaml"),
    +        {"scene": OmegaConf.load(root / "scene.yaml")},
    +        OmegaConf.from_cli(cli) if cli is not None else OmegaConf.from_cli(),
    +    )
    +    if cfg.run not in ("photo", "photo3d"):
    +        raise ValueError(f"run must be photo or photo3d, got {cfg.run}")
    +    return cfg
    +
    +
    +def compose_upstream_cfg(cfg: DictConfig) -> tuple[DictConfig, RootCfg]:
    +    overrides = ["+experiment=dl3dv", *cfg.upstream_overrides, f"optimizer.lr={cfg.lr}", f"seed={cfg.seed}"]
    +    with initialize_config_dir(config_dir=str(UPSTREAM_ROOT / "config"), version_base=None):
    +        cfg_dict = compose(config_name="main", overrides=overrides)
    +    set_cfg(cfg_dict)
    +    return cfg_dict, load_typed_root_config(cfg_dict)
    +
    +
    +def final_gaussians(output: Gaussians | dict) -> Gaussians:
    +    return output["gaussians"] if isinstance(output, dict) else output
    +
    +
    +def _fp32(value):
    +    if isinstance(value, Gaussians):
    +        return Gaussians(value.means.float(), value.covariances.float(), value.harmonics.float(), value.opacities.float())
    +    if isinstance(value, Tensor) and value.is_floating_point():
    +        return value.float()
    +    return value
    +
    +
    +def fp32_call(fn, *args, **kwargs):
    +    # Runs `fn` outside autocast with FP32 inputs (Gaussian adapter, CUDA rasterizer).
    +    with torch.autocast("cuda", enabled=False):
    +        return fn(*[_fp32(a) for a in args], **{k: _fp32(v) for k, v in kwargs.items()})
    +
    +
    +class Fp32Decoder(nn.Module):
    +    # The CUDA rasterizer only takes FP32.
    +    def __init__(self, decoder: nn.Module) -> None:
    +        super().__init__()
    +        self.decoder = decoder
    +
    +    def forward(self, *args, **kwargs):
    +        return fp32_call(self.decoder.forward, *args, **kwargs)
    +
    +    def render_depth(self, *args, **kwargs):
    +        return fp32_call(self.decoder.render_depth, *args, **kwargs)
    +
    +
    +class OverfitWrapper(ModelWrapper):
    +    # Upstream training step on a frozen DepthSplat with a trainable `gaussian_head`, plus an
    +    # optional `lambda_3d * loss_3d` on the Gaussians the encoder produced in that step.
    +    def __init__(self, *args, loss3d: Loss3D | None = None, lambda_3d: float = 0.0, **kwargs) -> None:
    +        super().__init__(*args, **kwargs)
    +        self.decoder = Fp32Decoder(self.decoder)
    +
    +        # An FP16 adapter loses covariance precision (Approach 2); the encoder calls
    +        # `.forward(...)` explicitly, so an instance attribute takes effect.
    +        adapter_forward = self.encoder.gaussian_adapter.forward
    +        self.encoder.gaussian_adapter.forward = lambda *a, **kw: fp32_call(adapter_forward, *a, **kw)
    +        self.loss3d = loss3d
    +        self.lambda_3d = lambda_3d
    +        for name, param in self.named_parameters():
    +            param.requires_grad = name.startswith(TRAINABLE)
    +        self._last_output = None
    +        self.encoder.register_forward_hook(self._capture)
    +
    +    def _capture(self, module, inputs, output) -> None:
    +        self._last_output = output
    +
    +    def train(self, mode: bool = True):
    +        # Lightning flips every module to train(); keep the frozen parts in eval mode.
    +        super().train(mode)
    +        self.encoder.eval()
    +        self.losses.eval()
    +        self.encoder.gaussian_head.train(mode)
    +        return self
    +
    +    def training_step(self, batch, batch_idx):
    +        total = super().training_step(batch, batch_idx)
    +        if self.loss3d is None:
    +            return total
    +        g = final_gaussians(self._last_output)
    +        terms = self.loss3d(g.means[-1], g.covariances[-1], g.opacities[-1])
    +        for name, value in terms.items():
    +            self.log(f"loss/3d_{name}", value)
    +        total = total + self.lambda_3d * terms["total"]
    +        self.log("loss/total_with_3d", total)
    +        return total
    +
    +    def validation_step(self, batch, batch_idx, dataloader_idx: int = 0):
    +        tag = VAL_TAGS[dataloader_idx]
    +        metrics, _, rgb = evaluate_batch(self, batch)
    +        for name, value in metrics.items():
    +            self.log(f"val/{tag}/{name}", value, add_dataloader_idx=False)
    +        if self.logger is not None and hasattr(self.logger, "log_image"):
    +            gt = torch.cat(list(batch["target"]["image"][0]), dim=-1)
    +            pred = torch.cat(list(rgb), dim=-1)
    +            self.logger.log_image(f"val/{tag}/gt_vs_pred", [torch.cat([gt, pred], dim=-2)], step=self.global_step)
    +
    +    def configure_optimizers(self):
    +        params = [p for p in self.parameters() if p.requires_grad]
    +        optimizer = torch.optim.AdamW(params, lr=self.optimizer_cfg.lr, weight_decay=self.optimizer_cfg.weight_decay)
    +        scheduler = torch.optim.lr_scheduler.OneCycleLR(
    +            optimizer, self.optimizer_cfg.lr, self.trainer.max_steps + 10,
    +            pct_start=0.01, cycle_momentum=False, anneal_strategy="cos",
    +        )
    +        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1}}
    +
    +    def on_save_checkpoint(self, checkpoint) -> None:
    +        # Only the trained head is stored; DepthSplat comes from the pretrained checkpoint.
    +        checkpoint["state_dict"] = {k: v for k, v in checkpoint["state_dict"].items() if k.startswith(TRAINABLE)}
    +
    +
    +@torch.no_grad()
    +def evaluate_batch(wrapper: OverfitWrapper, batch: dict) -> tuple[dict[str, float], Gaussians, Tensor]:
    +    # Photometric metrics and depth L1 to the GT depth on the target views of one batch.
    +    batch = wrapper.data_shim(batch)
    +    _, _, _, h, w = batch["target"]["image"].shape
    +    g = final_gaussians(wrapper.encoder(batch["context"], wrapper.global_step, deterministic=False))
    +    t = batch["target"]
    +    out = wrapper.decoder.forward(g, t["extrinsics"], t["intrinsics"], t["near"], t["far"], (h, w), depth_mode="depth")
    +    rgb, rgb_gt = out.color[0], t["image"][0]
    +    valid = t["depth"][0] > 0
    +    metrics = {
    +        "psnr": compute_psnr(rgb_gt, rgb).mean().item(),
    +        "ssim": compute_ssim(rgb_gt, rgb).mean().item(),
    +        "lpips": compute_lpips(rgb_gt, rgb).mean().item(),
    +        "depth_l1": (out.depth[0] - t["depth"][0]).abs()[valid].mean().item(),
    +    }
    +    return metrics, g, rgb
    +
    +
    +def build_model(cfg: DictConfig, loss3d: Loss3D | None = None) -> OverfitWrapper:
    +    _, root = compose_upstream_cfg(cfg)
    +    encoder, encoder_visualizer = get_encoder(root.model.encoder)
    +    wrapper = OverfitWrapper(
    +        root.optimizer, root.test, root.train, encoder, encoder_visualizer,
    +        get_decoder(root.model.decoder, root.dataset), get_losses(root.loss), None,
    +        loss3d=loss3d,
    +    )
    +    state = torch.load(REPO_ROOT / cfg.pretrained, map_location="cpu")
    +    state = state.get("state_dict", state)
    +    missing, unexpected = wrapper.load_state_dict(state, strict=False)
    +    bad = [k for k in missing if k.startswith("encoder.")] + list(unexpected)
    +    if bad:
    +        raise RuntimeError(f"pretrained checkpoint does not match the model: {bad[:10]}")
    +    return wrapper
    +
    +
    +def load_head(wrapper: OverfitWrapper, ckpt: Path) -> None:
    +    state = torch.load(ckpt, map_location="cpu")["state_dict"]
    +    if not state or any(not k.startswith(TRAINABLE) for k in state):
    +        raise RuntimeError(f"{ckpt} is not a gaussian_head checkpoint")
    +    missing, _ = wrapper.load_state_dict(state, strict=False)
    +    if any(k.startswith(TRAINABLE) for k in missing):
    +        raise RuntimeError(f"{ckpt} misses gaussian_head weights")
    diff --git a/thesis_demo/overfit.py b/thesis_demo/overfit.py
    new file mode 100644
    index 0000000..f93ca48
    --- /dev/null
    +++ b/thesis_demo/overfit.py
    @@ -0,0 +1,93 @@
    +"""Overfit DepthSplat's `gaussian_head` on one rendered SceneSplat scene.
    +
    +    python -m thesis_demo.overfit run=photo|photo3d wandb.entity=<entity> [key=value ...]
    +"""
    +from pathlib import Path
    +
    +import torch
    +from lightning_fabric.utilities.apply_func import move_data_to_device
    +from omegaconf import DictConfig, OmegaConf
    +from pytorch_lightning import Trainer
    +from pytorch_lightning.loggers import WandbLogger
    +from pytorch_lightning.plugins import MixedPrecision
    +from torch.utils.data import default_collate
    +
    +from . import REPO_ROOT
    +from .data import OverfitDataModule, RenderedScene
    +from .gt_gaussians import load_ply
    +from .losses import Loss3D
    +from .model_wrapper import OverfitWrapper, build_model, final_gaussians, load_cfg
    +
    +
    +def build_loss3d(cfg: DictConfig, scene: RenderedScene) -> Loss3D:
    +    gt = scene.observed_gt(load_ply(REPO_ROOT / cfg.scene.train.gt_ply), cfg.loss3d.visibility_tol, cfg.loss3d.num_gt_samples)
    +    print(f"loss_3d: {gt.means.shape[0]} observed GT Gaussians")
    +    return Loss3D(gt.means, gt.scales, gt.opacities, cfg.loss3d.chunk)
    +
    +
    +@torch.no_grad()
    +def calibrate_lambda_3d(wrapper: OverfitWrapper, example: dict) -> float:
    +    # lambda_3d such that lambda_3d * loss_3d equals the photometric loss at step 0.
    +    wrapper.cuda().eval()
    +    batch = wrapper.data_shim(move_data_to_device(default_collate([example]), "cuda"))
    +    _, _, _, h, w = batch["target"]["image"].shape
    +    g = final_gaussians(wrapper.encoder(batch["context"], 0, deterministic=False))
    +    t = batch["target"]
    +    out = wrapper.decoder.forward(g, t["extrinsics"], t["intrinsics"], t["near"], t["far"], (h, w))
    +    photo = 0.0
    +    for loss_fn in wrapper.losses:
    +        kwargs = {"valid_depth_mask": None}
    +        if loss_fn.name == "mse":
    +            kwargs.update(l1_loss=wrapper.train_cfg.l1_loss, clamp_large_error=wrapper.train_cfg.train_ignore_large_loss)
    +        photo = photo + loss_fn.forward(out, batch, g, 0, **kwargs).item()
    +    loss_3d = wrapper.loss3d(g.means[-1], g.covariances[-1], g.opacities[-1])["total"].item()
    +    return photo / loss_3d
    +
    +
    +def build_logger(cfg: DictConfig, output_dir: Path) -> WandbLogger | bool:
    +    if cfg.wandb.mode == "disabled":
    +        return False
    +    if cfg.wandb.entity in (None, "FelixGreg"):
    +        raise ValueError("set wandb.entity to the thesis W&B entity (not FelixGreg)")
    +    return WandbLogger(
    +        entity=cfg.wandb.entity, project=cfg.wandb.project, name=output_dir.name, save_dir=output_dir,
    +        mode=cfg.wandb.mode, log_model=False, config=OmegaConf.to_container(cfg, resolve=True),
    +    )
    +
    +
    +def main() -> None:
    +    cfg = load_cfg()
    +    output_dir = REPO_ROOT / (cfg.output_dir or f"outputs/{cfg.run}")
    +    output_dir.mkdir(parents=True, exist_ok=True)
    +    torch.manual_seed(cfg.seed)
    +
    +    data = OverfitDataModule(REPO_ROOT / cfg.scene.train.rendered, REPO_ROOT / cfg.scene.val.rendered, cfg.max_steps)
    +    loss3d = build_loss3d(cfg, data.train_scene) if cfg.run == "photo3d" else None
    +    wrapper = build_model(cfg, loss3d)
    +    if loss3d is not None:
    +        auto = cfg.loss3d.lambda_3d == "auto"
    +        wrapper.lambda_3d = calibrate_lambda_3d(wrapper, data.train_scene.example("target")) if auto else float(cfg.loss3d.lambda_3d)
    +        cfg.loss3d.lambda_3d = wrapper.lambda_3d
    +        print(f"lambda_3d = {wrapper.lambda_3d:.6g}")
    +
    +    # 16-mixed as in Approach 2: a small initial loss scale, the default 65536 overflows covariance grads.
    +    plugins = [] if str(cfg.precision) == "32" else [
    +        MixedPrecision("16-mixed", "cuda", torch.amp.GradScaler("cuda", init_scale=2**10)),
    +    ]
    +    trainer = Trainer(
    +        accelerator="gpu", devices=1, max_steps=cfg.max_steps, logger=build_logger(cfg, output_dir),
    +        val_check_interval=cfg.val_every_n_steps, check_val_every_n_epoch=None, num_sanity_val_steps=0,
    +        gradient_clip_val=0.5, log_every_n_steps=10, enable_checkpointing=False, enable_progress_bar=False,
    +        plugins=plugins,
    +    )
    +
    +    # Step-0 validation gives the zero-shot point of every validation curve.
    +    trainer.validate(wrapper, datamodule=data)
    +    trainer.fit(wrapper, datamodule=data)
    +    trainer.save_checkpoint(output_dir / "checkpoints" / "last.ckpt")
    +    print(f"saved {output_dir / 'checkpoints' / 'last.ckpt'}")
    +    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    +
    +
    +if __name__ == "__main__":
    +    main()
    diff --git a/thesis_demo/render_gt_views.py b/thesis_demo/render_gt_views.py
    new file mode 100644
    index 0000000..f815c89
    --- /dev/null
    +++ b/thesis_demo/render_gt_views.py
    @@ -0,0 +1,125 @@
    +"""Render the context, target, and held-out views of one GT 3DGS scene.
    +
    +Cameras (and the real frames for the fidelity check) come from the scene's DepthSplat-format
    +DL3DV chunk. Usage (keys of `configs/overfit/render.yaml`, overridable as `key=value`):
    +
    +    python -m thesis_demo.render_gt_views gt_ply=... chunk=... scene_key=... out=...
    +"""
    +from io import BytesIO
    +from pathlib import Path
    +
    +import torch
    +import torchvision.transforms.functional as TF
    +from einops import rearrange, repeat
    +from jaxtyping import Float
    +from omegaconf import OmegaConf
    +from PIL import Image
    +from torch import Tensor
    +
    +from . import REPO_ROOT
    +from .gt_gaussians import GTGaussians, covariances, load_ply, render_harmonics
    +from src.dataset.shims.crop_shim import rescale_and_crop
    +from src.evaluation.metrics import compute_psnr
    +from src.model.decoder.cuda_splatting import render_cuda
    +
    +
    +def convert_poses(poses: Float[Tensor, "view 18"]) -> tuple[Tensor, Tensor]:
    +    # Same as upstream DatasetDL3DV.convert_poses: normalized K and OpenCV c2w.
    +    v = poses.shape[0]
    +    intrinsics = repeat(torch.eye(3), "i j -> v i j", v=v).clone()
    +    fx, fy, cx, cy = poses[:, :4].T
    +    intrinsics[:, 0, 0] = fx
    +    intrinsics[:, 1, 1] = fy
    +    intrinsics[:, 0, 2] = cx
    +    intrinsics[:, 1, 2] = cy
    +    w2c = repeat(torch.eye(4), "i j -> v i j", v=v).clone()
    +    w2c[:, :3] = rearrange(poses[:, 6:], "v (i j) -> v i j", i=3, j=4)
    +    return w2c.inverse(), intrinsics
    +
    +
    +@torch.no_grad()
    +def render_view(
    +    gt: GTGaussians,
    +    extrinsics: Float[Tensor, "4 4"],
    +    intrinsics: Float[Tensor, "3 3"],
    +    near: float,
    +    far: float,
    +    shape: tuple[int, int],
    +    sh_degree: int,
    +) -> tuple[Float[Tensor, "3 h w"], Float[Tensor, "h w"]]:
    +    # RGB plus alpha-normalized depth (0 where the GT covers less than half a pixel).
    +    device = gt.means.device
    +    means = gt.means[None]
    +    cov = covariances(gt)[None]
    +    opacities = gt.opacities[None]
    +    ext, k = extrinsics[None].to(device), intrinsics[None].to(device)
    +    nr = torch.tensor([near], device=device)
    +    fr = torch.tensor([far], device=device)
    +    black = torch.zeros(1, 3, device=device)
    +    rgb = render_cuda(ext, k, nr, fr, shape, black, means, cov, render_harmonics(gt, sh_degree)[None], opacities)
    +    cam = (means - ext[:, None, :3, 3]) @ ext[0, :3, :3]
    +    z = repeat(cam[..., 2], "b g -> b g c ()", c=3)
    +    ones = torch.ones_like(z)
    +    depth = render_cuda(ext, k, nr, fr, shape, black, means, cov, z, opacities, use_sh=False).mean(dim=1)
    +    alpha = render_cuda(ext, k, nr, fr, shape, black, means, cov, ones, opacities, use_sh=False).mean(dim=1)
    +    depth = torch.where(alpha > 0.5, depth / alpha.clamp(min=1e-6), torch.zeros_like(depth))
    +    return rgb[0].clamp(0, 1), depth[0]
    +
    +
    +def main() -> None:
    +    cfg = OmegaConf.merge(
    +        OmegaConf.load(REPO_ROOT / "configs" / "overfit" / "render.yaml"), OmegaConf.from_cli(),
    +    )
    +    shape = tuple(cfg.image_shape)
    +    chunk = torch.load(cfg.chunk)
    +    matches = [x for x in chunk if x["key"] == cfg.scene_key]
    +    if len(matches) != 1:
    +        raise ValueError(f"scene {cfg.scene_key} not found once in {cfg.chunk}")
    +    example = matches[0]
    +    split = {name: list(cfg[name]) for name in ("context", "target", "heldout")}
    +    frames = split["context"] + split["target"] + split["heldout"]
    +    if len(set(frames)) != len(frames):
    +        raise ValueError("context, target, and held-out frames must be disjoint")
    +
    +    extrinsics, intrinsics = convert_poses(example["cameras"][frames])
    +    real = torch.stack([TF.to_tensor(Image.open(BytesIO(example["images"][i].numpy().tobytes()))) for i in frames])
    +    real, intrinsics = rescale_and_crop(real, intrinsics, shape, None)
    +
    +    gt = load_ply(Path(cfg.gt_ply)).to("cuda")
    +    images, depths = [], []
    +    for ext, k in zip(extrinsics, intrinsics):
    +        rgb, depth = render_view(gt, ext, k, cfg.near, cfg.far, shape, cfg.sh_degree)
    +        images.append(rgb.cpu())
    +        depths.append(depth.cpu())
    +    images, depths = torch.stack(images), torch.stack(depths)
    +    real_psnr = compute_psnr(real, images)
    +
    +    n_ctx, n_tgt = len(split["context"]), len(split["target"])
    +    positions = {
    +        "context": list(range(n_ctx)),
    +        "target": list(range(n_ctx, n_ctx + n_tgt)),
    +        "heldout": list(range(n_ctx + n_tgt, len(frames))),
    +    }
    +    out = Path(cfg.out)
    +    out.parent.mkdir(parents=True, exist_ok=True)
    +    torch.save({
    +        "scene": cfg.scene_key,
    +        "gt_ply": str(cfg.gt_ply),
    +        "images": images,
    +        "depths": depths,
    +        "extrinsics": extrinsics,
    +        "intrinsics": intrinsics,
    +        "index": torch.tensor(frames),
    +        "near": float(cfg.near),
    +        "far": float(cfg.far),
    +        "split": positions,
    +        "real_psnr": real_psnr,
    +    }, out)
    +    for name, pos in positions.items():
    +        print(f"{name:8s} frames {[frames[p] for p in pos]}  PSNR(GT render vs real) "
    +              f"{[round(real_psnr[p].item(), 2) for p in pos]}")
    +    print(f"saved {out}")
    +
    +
    +if __name__ == "__main__":
    +    main()
    diff --git a/thesis_demo/sh.py b/thesis_demo/sh.py
    new file mode 100644
    index 0000000..6cc7afc
    --- /dev/null
    +++ b/thesis_demo/sh.py
    @@ -0,0 +1,40 @@
    +import torch
    +from jaxtyping import Float
    +from torch import Tensor
    +
    +# Real SH normalization constants of degree 2 (same values as the 3DGS rasterizer).
    +SH_C2_2 = 0.31539156525252005
    +SH_C2_4 = 0.5462742152960396
    +
    +
    +def _e3nn_to_standard_matrix(d_sh: int) -> Float[Tensor, "d_sh d_sh"]:
    +    # The stock DepthSplat rasterizer evaluates SH in e3nn's axis convention, the
    +    # original 3DGS (and every 3DGS .ply) uses the standard one. Degrees 0 to 2 only.
    +    if d_sh not in (1, 4, 9):
    +        raise ValueError("Only SH degrees 0, 1 and 2 are supported.")
    +    r = SH_C2_4 / SH_C2_2
    +    m = torch.zeros(d_sh, d_sh, dtype=torch.float64)
    +    m[0, 0] = 1.0
    +    if d_sh >= 4:
    +        m[1, 2] = -1.0
    +        m[2, 3] = -1.0
    +        m[3, 1] = 1.0
    +    if d_sh == 9:
    +        m[4, 5] = -1.0
    +        m[5, 7] = 1.0
    +        m[6, 6] = -0.5
    +        m[6, 8] = 0.5 * r
    +        m[7, 4] = -1.0
    +        m[8, 6] = -1.5 / r
    +        m[8, 8] = -0.5
    +    return m
    +
    +
    +def e3nn_to_standard_sh(sh: Float[Tensor, "*batch 3 d_sh"]) -> Float[Tensor, "*batch 3 d_sh"]:
    +    m = _e3nn_to_standard_matrix(sh.shape[-1]).to(sh)
    +    return sh @ m.T
    +
    +
    +def standard_to_e3nn_sh(sh: Float[Tensor, "*batch 3 d_sh"]) -> Float[Tensor, "*batch 3 d_sh"]:
    +    m = torch.linalg.inv(_e3nn_to_standard_matrix(sh.shape[-1])).to(sh)
    +    return sh @ m.T
