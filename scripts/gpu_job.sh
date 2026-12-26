#!/usr/bin/env bash

# Run a GPU job in a detached tmux session, serialized by the GPU lock (queued jobs wait), logged to <log>.
# Usage: [NOTIFY=1] scripts/gpu_job.sh <session> <log> <cmd> [args...]
# NOTIFY=1: send a WandB alert (email) when the job ends, see scripts/gpu_notify.py.
set -euo pipefail
NAME=$1
LOG=$2
shift 2
mkdir -p "$(dirname "$LOG")"
CMD=$(printf "%q " "$@")
LOGQ=$(printf "%q" "$LOG")
NOTIFY_CMD=""
if [ "${NOTIFY:-0}" = 1 ]; then
    NOTIFY_PY=$(printf "%q" "$(cd "$(dirname "$0")" && pwd)/gpu_notify.py")
    NOTIFY_CMD="; poetry run python $NOTIFY_PY $(printf "%q" "$NAME") $LOGQ \$rc > $LOGQ.notify 2>&1"
fi
tmux new-session -d -s "$NAME" -c "$PWD" \
"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True flock /tmp/depthsplat_gpu.lock $CMD > $LOGQ 2>&1; rc=\$?; echo exit=\$rc >> $LOGQ$NOTIFY_CMD"
echo "started tmux session $NAME, log $LOG"
