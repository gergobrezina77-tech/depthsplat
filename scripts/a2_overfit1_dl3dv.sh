#!/usr/bin/env bash

# Approach 2 overfit run on 1 DL3DV scene with fixed views (6 context, 2 targets) and k ~ U[0.01, 1].
# DL3DV counterpart of scripts/a2_overfit1.sh; validation runs on the 10 held-out dl3dv_val10 scenes.
# Usage: scripts/a2_overfit1_dl3dv.sh [output_dir] [extra Hydra overrides...]
# 10 views: also pass approach2.val_index_path=assets/evaluation_index_a2_dl3dv_val10_10v.json
OUT=${1:-${OUT:-outputs/approach2/overfit1_dl3dv}}
ROOT=/mnt/hdd/depthsplat/datasets/dl3dv_overfit1
INDEX=assets/evaluation_index_a2_dl3dv_overfit1_6v.json

CUDA_VISIBLE_DEVICES=${GPU:-0} poetry run python -m src.approach2.train \
+experiment=dl3dv +approach2=dl3dv_small \
dataset.roots=[$ROOT] \
dataset.train_times_per_scene=1000 \
dataset.augment=false \
dataset/view_sampler=evaluation \
dataset.view_sampler.index_path=$INDEX \
dataset.view_sampler.num_context_views=6 \
approach2.val_root=/mnt/hdd/depthsplat/datasets/dl3dv_val10 \
approach2.val_index_path=assets/evaluation_index_a2_dl3dv_val10_6v.json \
approach2.val_image_scene=null \
data_loader.train.batch_size=1 \
trainer.max_steps=3000 \
trainer.val_check_interval=10 \
approach2.val_image_every=100 \
checkpointing.every_n_train_steps=500 \
checkpointing.save_top_k=-1 \
output_dir=$OUT \
"${@:2}"
