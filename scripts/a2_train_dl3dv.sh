#!/usr/bin/env bash

# Approach 2 training on DL3DV (head only, DepthSplat frozen), counterpart of scripts/a2_train.sh.
# Usage: scripts/a2_train_dl3dv.sh [output_dir] [extra Hydra overrides...]
OUT=${1:-${OUT:-outputs/approach2/dl3dv_full}}

CUDA_VISIBLE_DEVICES=${GPU:-0} poetry run python -m src.approach2.train \
+experiment=dl3dv +approach2=dl3dv_small \
dataset.roots=[/mnt/hdd/depthsplat/datasets/dl3dv] \
data_loader.train.batch_size=1 \
trainer.max_steps=30000 \
trainer.val_check_interval=1000 \
checkpointing.every_n_train_steps=5000 \
output_dir=$OUT \
"${@:2}"
