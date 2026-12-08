# Running trained heads on another machine

How to evaluate our trained checkpoints (Approach 2 heads, Approach 1 fine-tunes) on a machine other than the training box.
Code comes from GitHub (branch `approach2-score-head`); weights, datasets and the backbone come from the shared storage.

## 1. Shared storage

Everything large lives under one root, `/mnt/hdd/depthsplat` on the training machine (an internal drive, not a network share).
Make it reachable on the other machine (SMB/NFS export, `sshfs`, or a copy of the parts you need) and point the scripts at it:

```bash
export DEPTHSPLAT_SHARED=/path/to/depthsplat   # default: /mnt/hdd/depthsplat
```

Mounting it at `/mnt/hdd/depthsplat` makes the variable unnecessary.

| Path under the root | Content |
|---|---|
| `pretrained/` | Frozen DepthSplat backbones (RE10K 2-view, RE10K+DL3DV 4-10-view) |
| `runs/a2/<run>/checkpoints/` | Approach 2 head checkpoints; `runs/a2/README.md` lists the runs, `RUN.md` has command, commit and results |
| `runs/a1/<run>/checkpoints/` | Approach 1 full-model checkpoints |
| `outputs/<user>/` | Scratch runs (smoke tests, early overfits), undocumented |
| `datasets/` | `re10k`, `dl3dv`, and the val/overfit subsets |
| `env/wheels/` | Prebuilt rasterizer wheels (torch 2.4.0, CUDA 12.4, Python 3.10, sm_75 only) |
| `env/torch/hub/` | torch.hub cache: DINOv2 code + ViT-S weights, VGG16 for LPIPS |

## 2. Environment

```bash
git clone https://github.com/gergobrezina77-tech/depthsplat.git && cd depthsplat
git checkout approach2-score-head
poetry install
```

Rasterizers (`diff_gaussian_rasterization` and `mask_diff_gaussian_rasterization`): on an RTX 2080 Ti with the same
torch/CUDA/Python install the wheels from `$DEPTHSPLAT_SHARED/env/wheels/` (see `env/README.md` there); otherwise build
them with `scripts/install_rasterizer.sh` and `scripts/install_mask_rasterizer.sh`.

The encoder calls `torch.hub.load("facebookresearch/dinov2", ...)`, which downloads code and weights from GitHub on first use.
Without internet, use the shared cache and make the GitHub check fail fast (torch.hub falls back to the cache only on a URL error):

```bash
export TORCH_HOME=$DEPTHSPLAT_SHARED/env/torch https_proxy=http://127.0.0.1:9
```

## 3. Evaluate a head

`scripts/a2_eval.sh <head_ckpt> [data_root] [index_json] [output_dir] [hydra overrides...]`; numbers land in
`<output_dir>/metrics/budget_table.json`. `DATASET=re10k|dl3dv` picks the config and backbone, `VIEWS` the context views
(default 2 for RE10K, 6 for DL3DV), and the DL3DV index defaults to test129 (`assets/evaluation_index_a2_dl3dv_test_minus_val10_<VIEWS>v.json`).

```bash
R=$DEPTHSPLAT_SHARED/runs/a2

# DL3DV, 10 views, newest head; test129 at 10 views
DATASET=dl3dv VIEWS=10 scripts/a2_eval.sh $R/refine_dl3dv_10v_t2_acc3_30k/checkpoints/epoch_31-step_30000.ckpt \
  "" "" outputs/approach2/eval_dl3dv_10v \
  approach2.head_mode=refine approach2.precision=16-mixed \
  "approach2.eval_methods=[refine,refine_random,refine_opacity,random,opacity]"

# RE10K, 2 views, on the 200 val scenes
scripts/a2_eval.sh $R/refine_re10k_30k/checkpoints/epoch_20-step_30000.ckpt \
  $DEPTHSPLAT_SHARED/datasets/re10k_val200 "" outputs/approach2/eval_re10k \
  approach2.head_mode=refine approach2.head_norm=false approach2.precision=16-mixed
```

Overrides that must match the checkpoint (loading raises otherwise):

| Override | Value |
|---|---|
| `approach2.head_mode` | `refine` for every `refine_*` run, `score` for the early score-head runs |
| `approach2.head_norm` | `false` for heads trained before 2026-11-26 (`refine_re10k_30k`, `refine_re10k_6v_t2_acc4_30k`, `refine_dl3dv_6v_t2_acc3_30k`); the config default `true` for the rest |
| `approach2.head_channels` | `[32,64,96,128,256]` for the `*_deep5` runs |

Use `approach2.precision=16-mixed` to match our reported numbers. Other entry points take the same arguments:
`MODULE=src.approach2.dump_renders` (render dumps for grids, add `approach2.save_grids=true`) and
`MODULE=src.approach2.export_3d` (PLY files + fly-through videos).

Approach 1 checkpoints: `scripts/a1_eval.sh <ckpt> [data_root] [index_json] [output_dir]`, which also reads `DEPTHSPLAT_SHARED`.

## Known limits

- Training scripts (`scripts/a2_train*.sh`, `scripts/a2_overfit*.sh`) and the tests still use `/mnt/hdd/depthsplat` paths directly.
- `GPU=<id>` picks the GPU (default 0).
