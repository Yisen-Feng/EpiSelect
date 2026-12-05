#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" inference
ARGS=(-m model.plugin.deploy
  --dataset "$DATASET" --output_dir "$RUN_DIR"
  --base_url "http://127.0.0.1:${PORT}/v1" --model_name default
  --scheduler "$SCHEDULER" --workers "${WORKERS:-8}"
  --data_range "${SPLIT_INDEX:-0}" "${SPLIT_COUNT:-1}")
exec python "${ARGS[@]}"
