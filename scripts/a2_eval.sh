#!/usr/bin/env bash

# Budget eval of an Approach 2 head checkpoint. HEAD_CKPT is required for score, refine, refine_random, refine_opacity;
# without it pass approach2.eval_methods=[random,opacity] (evaluate.py raises otherwise).
# DATASET=re10k|dl3dv picks config, backbone and defaults; DEPTHSPLAT_SHARED = shared storage root (docs/approach-2-inference.md).
# Usage: scripts/a2_eval.sh [head_ckpt] [data_root] [index_json] [output_dir] [hydra overrides...]
SHARED=${DEPTHSPLAT_SHARED:-/mnt/hdd/depthsplat}
DATASET=${DATASET:-re10k}
case $DATASET in
    re10k)
        BACKBONE=depthsplat-gs-small-re10k-256x256-view2-cfeab6b1.pth
        VIEWS=${VIEWS:-2}
        ROOT=${2:-${ROOT:-$SHARED/datasets/re10k_overfit5}}
        INDEX=${3:-${INDEX:-$ROOT/evaluation_index.json}} ;;
    dl3dv)
        BACKBONE=depthsplat-gs-small-re10kdl3dv-448x768-randview4-10-c08188db.pth
        VIEWS=${VIEWS:-6}
        ROOT=${2:-${ROOT:-$SHARED/datasets/dl3dv}}
        INDEX=${3:-${INDEX:-assets/evaluation_index_a2_dl3dv_test_minus_val10_${VIEWS}v.json}} ;;
    *)
        echo "DATASET must be re10k or dl3dv, got: $DATASET" >&2
        exit 1 ;;
esac
HEAD_CKPT=${1:-${HEAD_CKPT:-}}
OUT=${4:-${OUT:-outputs/approach2/eval}}

CUDA_VISIBLE_DEVICES=${GPU:-0} poetry run python -m ${MODULE:-src.approach2.evaluate} \
+experiment=$DATASET +approach2=${DATASET}_small mode=test \
dataset/view_sampler=evaluation \
dataset.view_sampler.index_path=$INDEX \
dataset.view_sampler.num_context_views=$VIEWS \
dataset.roots=[$ROOT] \
checkpointing.pretrained_model=${PRETRAINED:-$SHARED/pretrained/$BACKBONE} \
approach2.head_ckpt=${HEAD_CKPT:-null} \
output_dir=$OUT \
"${@:5}"
