#!/usr/bin/env bash

# Approach 3 rung overfit run: the R0 recipe (1 DL3DV scene, 10 context views, 6000 steps, val on dl3dv_val10)
# for one rung of the transformer-head ladder (config/approach3/<rung>.yaml, composed as +approach3=<rung>).
# Usage: scripts/a3_overfit1_dl3dv.sh <rung> [output_dir] [extra Hydra overrides...]
# Default output_dir: outputs/approach3/<rung>_overfit1_dl3dv_10v_6k
# Memory smoke run: scripts/a3_overfit1_dl3dv.sh r5 outputs/approach3/r5_smoke50 trainer.max_steps=50
# Launch through scripts/gpu_job.sh (it queues on the GPU lock), never directly on a busy GPU.
RUNG=$1
if [ -z "$RUNG" ] || [ ! -f "config/approach3/$RUNG.yaml" ]; then
    echo "Usage: $0 <rung> [output_dir] [extra Hydra overrides...]" >&2
    echo "Available rungs: $(ls config/approach3 2>/dev/null | sed 's/\.yaml$//' | tr '\n' ' ')" >&2
    exit 2
fi
OUT=${2:-outputs/approach3/${RUNG}_overfit1_dl3dv_10v_6k}

exec scripts/a2_overfit1_dl3dv.sh "$OUT" \
+approach3=$RUNG \
trainer.max_steps=6000 \
trainer.val_check_interval=100 \
dataset.view_sampler.num_context_views=10 \
dataset.view_sampler.index_path=assets/evaluation_index_a2_dl3dv_overfit1_10v.json \
approach2.val_index_path=assets/evaluation_index_a2_dl3dv_val10_10v.json \
"${@:3}"
