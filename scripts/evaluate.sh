#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" inference
exec python -m eval.eval --anno_path "$ANNO_PATH" --result_dir "$RESULT_DIR" \
  --confidence_threshold 5 --max_fail_num "${MAX_FAIL_NUM:-1}"
