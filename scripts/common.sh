#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export DECORD_EOF_RETRY_MAX=20480
export TACoS_VIDEO_DIR NLQ_VIDEO_DIR
export CONFIDENCE=true SEPERATE_TRAINING=true
SCHEDULER=tacos_narration_confidence_workflow
PORT=${PORT:-8000}
ROLLOUT_PORT=${ROLLOUT_PORT:-8510}

# Use the same benchmark in the service, client and evaluator.
BENCHMARK=${BENCHMARK:-tacos}
case "$BENCHMARK" in
  tacos)  name=TACoS;  annotations=data/tacos;  split=test ;;
  nlq-v1) name=NLQ_v1; annotations=data/NLQ_v1; split=val ;;
  nlq-v2) name=NLQ_v2; annotations=data/NLQ_v2; split=val ;;
  *) echo "Unknown benchmark: $BENCHMARK (choose tacos, nlq-v1 or nlq-v2)" >&2; exit 2 ;;
esac

TRAIN_DATASET=${TRAIN_DATASET:-$name-train_grpo-select_video_workflow_confidence}
DATASET=${DATASET:-$name-$split-select_video_workflow_confidence}
RUN_DIR=${RUN_DIR:-$PWD/result/$1/$BENCHMARK}
if [[ $1 == train ]]; then
  MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}
else
  MODEL_PATH=${MODEL_PATH:-${CHECKPOINT_ROOT:-$PWD/../EpiSelect-models}/$BENCHMARK}
  ANNO_PATH=${ANNO_PATH:-$annotations/$split.jsonl}
  RESULT_DIR=${RESULT_DIR:-$RUN_DIR/$DATASET}
fi
